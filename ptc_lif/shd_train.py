"""One resumable SHD run; official test evaluation is a separate operation."""

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import tempfile
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F

from .neuron import PTCLIF


CALIBRATED_VARIANT = "magnitude_calibrated"


_SCHEMA_VERSION = 1
_LATEST = "latest.pt"
StopCheck = Callable[[], str | None]


@dataclass(frozen=True)
class RunConfig:
    variant: str
    seed: int
    gain: float
    epochs: int = 60
    batch_size: int = 128
    lr: float = 0.001
    weight_decay: float = 0.0001
    clip_grad: float = 1.0
    channels: int = 700
    hidden: int = 128
    classes: int = 20

    def __post_init__(self) -> None:
        if self.variant not in ("shared", "event", "polarity", "magnitude", CALIBRATED_VARIANT):
            raise ValueError(f"unknown SHD variant: {self.variant!r}")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        for name in ("epochs", "batch_size", "channels", "hidden", "classes"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("gain", "lr", "weight_decay", "clip_grad"):
            value = getattr(self, name)
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or (value < 0 if name == "weight_decay" else value <= 0)):
                sign = "non-negative" if name == "weight_decay" else "positive"
                raise ValueError(f"{name} must be finite and {sign}")


class _Classifier(nn.Module):
    def __init__(self, config: RunConfig, *, gate_calibration=None) -> None:
        super().__init__()
        # Linear's default initialization consumes the global CPU RNG even though
        # Xavier overwrites it. The fork keeps that from changing the caller's RNG.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            self.input = nn.Linear(config.channels, config.hidden, bias=False,
                                   dtype=torch.float32)
            self.neuron = PTCLIF(config.hidden, config.variant,
                                 gate_calibration=gate_calibration).float()
            self.head = nn.Linear(config.hidden, config.classes, dtype=torch.float32)
            generator = torch.Generator(device="cpu").manual_seed(config.seed)
            nn.init.xavier_uniform_(self.input.weight, gain=config.gain, generator=generator)
            nn.init.xavier_uniform_(self.head.weight, generator=generator)
            nn.init.zeros_(self.head.bias)

    def forward(self, inputs, *, return_spikes=False):
        spikes = self.neuron(self.input(inputs)).spikes
        logits = self.head(spikes.mean(dim=0))
        return (logits, spikes) if return_spikes else logits


def _device(device) -> torch.device:
    result = torch.device(device)
    if result.type == "cpu":
        return torch.device("cpu")
    if result.type == "cuda":
        return (torch.device("cuda", torch.cuda.current_device())
                if result.index is None else result)
    raise ValueError("SHD supports CPU and CUDA devices")


def _atomic_save(path: Path, state: dict) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _load(path: Path, config: RunConfig | None = None) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError(f"unsupported checkpoint schema: {path}")
    if config is not None and state.get("config") != asdict(config):
        raise ValueError(f"checkpoint config does not match the requested run: {path}")
    return state


def _validate_cache(cache, kind: str, config: RunConfig) -> None:
    if cache.kind != kind:
        raise ValueError(f"expected a {kind!r} SHD cache, got {cache.kind!r}")
    if cache.channels != config.channels or cache.steps < 1:
        raise ValueError("cache dimensions do not match the run")


def _batch(cache, ids, device):
    inputs, labels = cache.batch(ids, device)
    return inputs.float(), labels.long()


def _epoch_order(train_ids, seed: int, epoch: int) -> list[int]:
    # A fresh CPU generator depends only on the frozen run seed and epoch.
    # Neither the model, optimizer, nor cache batches consume randomness.
    epoch_seed = (seed + epoch * 0x9E3779B97F4A7C15) % 2**64
    generator = torch.Generator(device="cpu").manual_seed(epoch_seed)
    indices = torch.randperm(len(train_ids), generator=generator, device="cpu").tolist()
    return [train_ids[index] for index in indices]


def _keep_going() -> None:
    return None


@torch.no_grad()
def _evaluate(model, cache, ids, batch_size, device, poll, *, spike_rates=False):
    model.eval()
    loss_sum = 0.0
    correct = 0
    if spike_rates:
        positive = torch.zeros((), device=device, dtype=torch.int64)
        negative = torch.zeros_like(positive)
        spike_count = 0
    for offset in range(0, len(ids), batch_size):
        reason = poll()
        if reason is not None:
            return None, reason
        inputs, labels = _batch(cache, ids[offset:offset + batch_size], device)
        with torch.autocast(device_type=device.type, enabled=False):
            if spike_rates:
                logits, spikes = model(inputs, return_spikes=True)
                positive += torch.count_nonzero(spikes > 0)
                negative += torch.count_nonzero(spikes < 0)
                spike_count += spikes.numel()
                del spikes
            else:
                logits = model(inputs)
            loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
    reason = poll()
    if reason is not None:
        return None, reason
    metrics = {"accuracy": correct / len(ids), "loss": loss_sum / len(ids)}
    if spike_rates:
        n_positive, n_negative = positive.item(), negative.item()
        metrics["spike_rates"] = {
            "positive": n_positive / spike_count,
            "negative": n_negative / spike_count,
            "silent": (spike_count - n_positive - n_negative) / spike_count,
        }
    return metrics, None


def _result(state: dict) -> dict:
    best_epoch = state["best_epoch"]
    return {
        "status": state["status"],
        "epoch": state["epoch"],
        "global_step": state["global_step"],
        "best_val_accuracy": state["best_val_accuracy"],
        "best_epoch": best_epoch,
        "best_spike_rates": (None if best_epoch is None else
                             state["history"][best_epoch - 1]["val_spike_rates"]),
        "history": state["history"],
        "stop_reason": state["stop_reason"],
    }


def _checkpoint_gate(weights):
    return weights["neuron.gate_m"], weights["neuron.gate_h"]


def _verify_calibrated_state(state, gate_calibration, run_binding):
    if state.get("run_binding") != run_binding:
        raise ValueError("checkpoint calibration/plan binding does not match the requested run")
    expected = tuple(torch.as_tensor(x, dtype=torch.float32, device="cpu")
                     for x in gate_calibration)
    for weights in (state["model"], state["best_model"]):
        if weights is not None and not all(
            actual.dtype == torch.float32 and torch.equal(actual, frozen)
            for actual, frozen in zip(_checkpoint_gate(weights), expected)
        ):
            raise ValueError("checkpoint buffers do not match the frozen calibration")


def run_training(
    config: RunConfig, *, cache, run_dir, device, should_stop: StopCheck | None = None,
    checkpoint_every: int = 10, gate_calibration=None, run_binding: str | None = None,
) -> dict:
    """Train using only the train/val cache; resume from ``run_dir/latest.pt``.

    The checkpoint interval is measured in optimizer steps across epochs. A
    stop request is polled at safe batch boundaries. Validation is committed
    with the epoch or redone from its start, without replaying saved training.
    A run directory has one writer; the caller manages scheduling/signals.
    """
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError("checkpoint_every must be a positive integer")
    calibrated = config.variant == CALIBRATED_VARIANT
    if calibrated:
        if (gate_calibration is None or len(gate_calibration) != 2
                or not isinstance(run_binding, str) or len(run_binding) != 64
                or any(c not in "0123456789abcdef" for c in run_binding)):
            raise ValueError("calibrated training requires buffers and a SHA-256 plan binding")
    elif gate_calibration is not None or run_binding is not None:
        raise ValueError("calibration and plan binding are only for calibrated training")
    _validate_cache(cache, "train", config)
    device = _device(device)
    path = Path(run_dir) / _LATEST
    state = None
    if path.exists():
        state = _load(path, config)
        if state["dataset_fingerprint"] != cache.fingerprint:
            raise ValueError(f"checkpoint dataset fingerprint does not match the cache: {path}")
        if state["device"] != str(device):
            raise ValueError(f"checkpoint device does not match the requested device: {path}")
        if calibrated:
            _verify_calibrated_state(state, gate_calibration, run_binding)
        if state["status"] == "complete":
            return _result(state)

    train_ids = [int(sample_id) for sample_id in cache.train_ids]
    val_ids = [int(sample_id) for sample_id in cache.val_ids]
    if not train_ids or not val_ids:
        raise ValueError("training and validation splits must both be non-empty")
    batch_count = (len(train_ids) + config.batch_size - 1) // config.batch_size
    poll = _keep_going if should_stop is None else should_stop

    model = _Classifier(config, gate_calibration=gate_calibration).to(device)
    optimizer = torch.optim.AdamW(
        [{"params": [*model.input.parameters(), *model.head.parameters()]},
         {"params": model.neuron.parameters(), "weight_decay": 0.0}],
        lr=config.lr, weight_decay=config.weight_decay, foreach=False, fused=False,
    )

    def save(status="running", reason=None):
        state["status"] = status
        state["stop_reason"] = reason
        state["model"] = model.state_dict()
        state["optimizer"] = optimizer.state_dict()
        _atomic_save(path, state)

    if state is None:
        state = {
            "schema_version": _SCHEMA_VERSION,
            "config": asdict(config),
            "dataset_fingerprint": cache.fingerprint,
            "device": str(device),
            "epoch": 0,
            "next_batch": 0,
            "global_step": 0,
            "train_loss_sum": 0.0,
            "train_correct": 0,
            "train_examples": 0,
            "best_val_accuracy": None,
            "best_epoch": None,
            "best_model": None,
            "history": [],
        }
        if calibrated:
            state["run_binding"] = run_binding
        path.parent.mkdir(parents=True, exist_ok=True)
        save()
    else:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])

    while state["epoch"] < config.epochs:
        epoch = state["epoch"] + 1
        if state["next_batch"] < batch_count:
            order = _epoch_order(train_ids, config.seed, epoch)
            model.train()
            for batch_index in range(state["next_batch"], batch_count):
                reason = poll()
                if reason is not None:
                    save("paused", reason)
                    return _result(state)
                offset = batch_index * config.batch_size
                inputs, labels = _batch(cache, order[offset:offset + config.batch_size], device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=False):
                    logits = model(inputs)
                    loss = F.cross_entropy(logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.clip_grad,
                                         error_if_nonfinite=True, foreach=False)
                optimizer.step()

                count = labels.numel()
                state["train_examples"] += count
                state["train_loss_sum"] += loss.item() * count
                state["train_correct"] += (logits.detach().argmax(dim=1) == labels).sum().item()
                del inputs, labels, logits, loss
                state["next_batch"] = batch_index + 1
                state["global_step"] += 1
                if state["global_step"] % checkpoint_every == 0:
                    save()

        validation, reason = _evaluate(
            model, cache, val_ids, config.batch_size, device, poll, spike_rates=True,
        )
        if reason is not None:
            save("paused", reason)
            return _result(state)

        accuracy = validation["accuracy"]
        state["history"].append({
            "epoch": epoch,
            "train_loss": state["train_loss_sum"] / state["train_examples"],
            "train_accuracy": state["train_correct"] / state["train_examples"],
            "val_loss": validation["loss"],
            "val_accuracy": accuracy,
            "val_spike_rates": validation["spike_rates"],
        })
        if state["best_val_accuracy"] is None or accuracy > state["best_val_accuracy"]:
            state["best_val_accuracy"] = accuracy
            state["best_epoch"] = epoch
            state["best_model"] = {
                name: weight.detach().to(device="cpu", copy=True)
                for name, weight in model.state_dict().items()
            }
        state.update(epoch=epoch, next_batch=0, train_loss_sum=0.0,
                     train_correct=0, train_examples=0)
        save("complete" if epoch == config.epochs else "running")

    return _result(state)


def _best_model(state: dict, device: torch.device) -> nn.Module:
    if state["status"] != "complete" or state["best_model"] is None:
        raise ValueError("best model requires a completed training run")
    config = RunConfig(**state["config"])
    calibration = (_checkpoint_gate(state["best_model"])
                   if config.variant == CALIBRATED_VARIANT else None)
    model = _Classifier(config, gate_calibration=calibration)
    model.load_state_dict(state["best_model"])
    return model.to(device).eval()


def load_best(run_dir, *, device="cpu") -> nn.Module:
    """Load a completed run's earliest validation-best model without using data."""
    return _best_model(_load(Path(run_dir) / _LATEST), _device(device))


def evaluate_test(
    config: RunConfig, *, cache, run_dir, device, should_stop: StopCheck | None = None,
) -> dict:
    """Explicitly evaluate a completed run on the official test cache.

    No training checkpoint is modified. A stopped evaluation is not counted and
    can be restarted from its beginning. The caller is responsible for freezing
    all experimental choices before invoking this operation.
    """
    _validate_cache(cache, "test", config)
    state = _load(Path(run_dir) / _LATEST, config)
    device = _device(device)
    model = _best_model(state, device)
    ids = range(len(cache.labels))
    if not ids:
        raise ValueError("test split must be non-empty")
    metrics, reason = _evaluate(model, cache, ids, config.batch_size, device,
                                _keep_going if should_stop is None else should_stop)
    if reason is not None:
        return {"status": "paused", "accuracy": None, "count": 0, "stop_reason": reason}
    return {"status": "complete", "accuracy": metrics["accuracy"], "count": len(ids)}
