"""Resumable B5 training on the unchanged B1 optimizer, split and epoch order."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .shd_b5_model import B5Classifier, MASK_RULE, make_masks
from .shd_train import RunConfig, _atomic_save, _epoch_order

GATES = ("event", "spike_sign", "residual_sign")


@dataclass(frozen=True)
class B5Config:
    gate: str
    seed: int
    reset: str = "mixed"
    gain: float = 4
    epochs: int = 60
    batch_size: int = 128
    lr: float = 0.001
    weight_decay: float = 0.0001
    clip_grad: float = 1.0
    channels: int = 700
    hidden: int = 128
    classes: int = 20

    def __post_init__(self):
        if self.gate not in (*GATES, "shared") or self.reset not in ("mixed", "standard"):
            raise ValueError("invalid B5 gate/reset")
        settings = asdict(self)
        settings.pop("gate")
        settings.pop("reset")
        RunConfig("shared", **settings)  # Same validation of numerical settings as B1.


class Paused(Exception):
    """A cooperative stop was requested at a batch boundary."""


def check_stop(stop):
    if reason := stop():
        raise Paused(reason)


class MaskedCache:
    """Per-process immutable-by-convention mask table in original sample-ID order."""

    def __init__(self, cache, hidden=128):
        if cache.kind not in ("train", "test"):
            raise ValueError("unknown SHD cache kind")
        self.cache = cache
        self.hidden = hidden
        ids = np.arange(len(cache.labels), dtype='<i8')
        split_tag = int(cache.kind == "test")
        self._masks = make_masks(ids, split_tag=split_tag, steps=cache.steps, channels=hidden)
        self.manifest = {
            "rule": MASK_RULE, "rule_sha256": sha256(MASK_RULE.encode()).hexdigest(),
            "numpy": np.__version__, "split_tag": split_tag, "storage_order": "original_id,time,channel",
            "shape": list(self._masks.shape), "mask_sha256": sha256(self._masks).hexdigest(),
            "original_ids_sha256_le_i64": sha256(ids).hexdigest(),
            "train_ids_sha256_le_i64": sha256(np.asarray(cache.train_ids, dtype='<i8')).hexdigest(),
            "val_ids_sha256_le_i64": sha256(np.asarray(cache.val_ids, dtype='<i8')).hexdigest(),
        }

    def batch(self, ids, device, *, reset="mixed"):
        ids = np.asarray(ids, dtype=np.int64)
        inputs, labels = self.cache.batch(ids, device)
        mask = (torch.from_numpy(self._masks[ids]).to(device=device, dtype=torch.bool).transpose(0, 1)
                if reset == "mixed" else None)
        return inputs, labels, mask

    def batches(self, ids, config, device, stop=lambda: None):
        for offset in range(0, len(ids), config.batch_size):
            check_stop(stop)
            yield self.batch(ids[offset:offset + config.batch_size], device, reset=config.reset)
        check_stop(stop)


def _identity(config, data, device, plan):
    return {"version": 1, "config": asdict(config), "device": str(device),
            "dataset_fingerprint": data.cache.fingerprint, "mask_sha256": data.manifest["mask_sha256"],
            "plan_sha256": plan}


def read_checkpoint(path, config, data, device, plan):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["identity"] != _identity(config, data, device, plan):
        raise ValueError(f"checkpoint binding differs: {path}")
    return state


def load_model(weights, config, device):
    model = B5Classifier(config).to(device)
    model.load_state_dict(weights)
    return model.eval()


@torch.no_grad()
def evaluate(model, batches, *, spike_rates=False):
    model.eval()
    correct = count = 0
    loss = 0.0
    rates = None
    if spike_rates:
        positive = torch.zeros((), dtype=torch.int64, device=next(model.parameters()).device)
        negative = torch.zeros_like(positive)
        slots = 0
    for inputs, labels, mask in batches:
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            if spike_rates:
                logits, spikes = model(inputs, mask, return_spikes=True)
                positive += (spikes > 0).count_nonzero()
                negative += (spikes < 0).count_nonzero()
                slots += spikes.numel()
            else:
                logits = model(inputs, mask)
            loss += F.cross_entropy(logits, labels, reduction="sum").item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
        count += labels.numel()
    if not count:
        raise ValueError("empty evaluation split")
    if spike_rates:
        pos, neg = positive.item(), negative.item()
        rates = {"positive": pos / slots, "negative": neg / slots, "silent": (slots - pos - neg) / slots}
    return {"correct": correct, "n": count, "accuracy": correct / count, "loss": loss,
            "spike_rates": rates}


def train(config, *, data, run_dir: Path, device, plan, stop=lambda: None, every=10, progress=None):
    """Checkpoint by batch; validation never commits partially. Return a completed state."""
    if (data.cache.kind != "train" or data.hidden != config.hidden
            or data.cache.channels != config.channels or every < 1):
        raise ValueError("training requires matching train data and a positive checkpoint interval")
    train_ids = list(map(int, data.cache.train_ids))
    val_ids = list(map(int, data.cache.val_ids))
    if not train_ids or not val_ids:
        raise ValueError("training requires nonempty train and validation splits")
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "latest.pt"
    state = read_checkpoint(path, config, data, device, plan) if path.exists() else None
    if state is not None and state["status"] == "complete":
        return state
    model = B5Classifier(config).to(device)
    optimizer = torch.optim.AdamW(
        [{"params": [*model.input.parameters(), *model.head.parameters()]},
         {"params": model.neuron.parameters(), "weight_decay": 0.0}],
        lr=config.lr, weight_decay=config.weight_decay, foreach=False, fused=False,
    )
    tick = time.monotonic()

    def save(status="running", reason=None):
        nonlocal tick
        now = time.monotonic()
        state["active_seconds"] += now - tick
        tick = now
        state.update(status=status, stop_reason=reason, model=model.state_dict(), optimizer=optimizer.state_dict())
        _atomic_save(path, state)

    if state is None:
        state = {"identity": _identity(config, data, device, plan), "epoch": 0, "next_batch": 0,
                 "global_step": 0, "train_loss_sum": 0.0, "train_correct": 0, "train_examples": 0,
                 "best_epoch": None, "best_correct": -1, "best_model": None, "history": [],
                 "active_seconds": 0.0}
        save()
    else:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])

    try:
        while state["epoch"] < config.epochs:
            epoch = state["epoch"] + 1
            order = _epoch_order(train_ids, config.seed, epoch)
            model.train()
            for offset in range(state["next_batch"] * config.batch_size, len(order), config.batch_size):
                check_stop(stop)
                inputs, labels, mask = data.batch(order[offset:offset + config.batch_size], device,
                                                  reset=config.reset)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=False):
                    logits = model(inputs, mask)
                    loss = F.cross_entropy(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_grad,
                                               error_if_nonfinite=True, foreach=False)
                optimizer.step()
                count = labels.numel()
                state["train_examples"] += count
                state["train_loss_sum"] += loss.item() * count
                state["train_correct"] += (logits.detach().argmax(dim=1) == labels).sum().item()
                del inputs, labels, mask, logits, loss
                state["next_batch"] += 1
                state["global_step"] += 1
                if state["global_step"] % every == 0:
                    save()
            validation = evaluate(model, data.batches(val_ids, config, device, stop), spike_rates=True)
            if validation["correct"] > state["best_correct"]:
                state.update(best_epoch=epoch, best_correct=validation["correct"], best_model={
                    name: weights.detach().to(device="cpu", copy=True)
                    for name, weights in model.state_dict().items()})
            row = {"epoch": epoch, "train_loss": state["train_loss_sum"] / state["train_examples"],
                   "train_correct": state["train_correct"], "train_n": state["train_examples"],
                   "validation": validation}
            state["history"].append(row)
            state.update(epoch=epoch, next_batch=0, train_loss_sum=0.0, train_correct=0, train_examples=0)
            save("complete" if epoch == config.epochs else "running")
            if progress is not None:
                progress(row, state)
    except Paused as exc:
        save("paused", str(exc))
        raise
    return state


def checkpoint_metrics(state):
    return {key: state[key] for key in ("status", "epoch", "global_step", "best_epoch", "best_correct",
                                         "history", "active_seconds", "stop_reason")}
