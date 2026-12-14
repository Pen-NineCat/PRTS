"""Standalone SHD pilot/formal/diagnostic runner for PolarLIF v2 (persistent dual-TC LIF).

Zero modification to frozen v1 files (``neuron.py``, ``shd.py``, ``shd_train.py``, etc.).
Matches B1's exact SHD backbone (700 -> 128 -> 20, gain=4, batch=128, 60 epochs, AdamW lr=1e-3,
wd=1e-4 on linear / 0.0 on neuron, paired init, deterministic FP32, exact epoch order),
while adding:
  - Per-channel median |V| calibration of ``knee_m`` from trained ``v2:shared`` (train-only, unlabeled)
    so ``v2:magnitude_pwl`` has balanced 50/50 inner/outer carry exposure (avoiding B2 saturation).
  - Validation-side 100%-step carry exposure audit, learned time-constant summary, and
    mean-preserving closed-loop replay (``on -> mid``, parallel to B3-R).
  - Strict train/val isolation: ``pilot`` / ``formal`` NEVER open official test cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .neuron_v2 import PolarLIFV2, V2_VARIANTS
from .shd_data import SHDCache, load_cache
from .shd_train import _batch, _epoch_order

VERSION = "ptclif-shd-v2-v1"
_CAL_PREFIX = "SHD-v2-cal-v1:"
_CAL_SAMPLES = 1024
_MIN_KNEE = 1e-3


@dataclass(frozen=True)
class V2RunConfig:
    variant: str
    seed: int
    gain: float = 4.0
    epochs: int = 60
    batch_size: int = 128
    lr: float = 0.001
    weight_decay: float = 0.0001
    clip_grad: float = 1.0
    channels: int = 700
    hidden: int = 128
    classes: int = 20

    def __post_init__(self) -> None:
        if self.variant not in V2_VARIANTS:
            raise ValueError(f"unknown PolarLIFV2 variant: {self.variant!r}")


class SHDV2Classifier(nn.Module):
    """Exact B1-paired 700 -> 128 -> 20 classifier around PolarLIFV2."""

    def __init__(self, config: V2RunConfig, *, knee_m: float | Tensor = 0.5) -> None:
        super().__init__()
        self.config = config
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            self.input = nn.Linear(config.channels, config.hidden, bias=False, dtype=torch.float32)
            self.neuron = PolarLIFV2(config.hidden, config.variant, reset="soft", knee_m=knee_m).float()
            self.head = nn.Linear(config.hidden, config.classes, dtype=torch.float32)
            gen = torch.Generator(device="cpu").manual_seed(config.seed)
            nn.init.xavier_uniform_(self.input.weight, gain=config.gain, generator=gen)
            nn.init.xavier_uniform_(self.head.weight, generator=gen)
            nn.init.zeros_(self.head.bias)

    def forward(self, inputs: Tensor, *, return_spikes: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        currents = self.input(inputs)
        spikes = self.neuron.forward_spikes(currents)
        logits = self.head(spikes.mean(dim=0))
        return (logits, spikes) if return_spikes else logits

    def trace(self, inputs: Tensor):
        currents = self.input(inputs)
        out = self.neuron(currents)
        logits = self.head(out.spikes.mean(dim=0))
        return logits, out


def _calibration_ids(train_ids: list[int], max_samples: int = _CAL_SAMPLES) -> list[int]:
    ids = [int(i) for i in train_ids]
    n = min(len(ids), max_samples)
    return sorted(ids, key=lambda i: (hashlib.sha256(f"{_CAL_PREFIX}{i}".encode("ascii")).digest(), i))[:n]


@torch.no_grad()
def calibrate_knee_from_shared(
    shared_model: SHDV2Classifier,
    cache: SHDCache,
    device: torch.device,
    *,
    max_samples: int = _CAL_SAMPLES,
    batch_size: int = 128,
) -> tuple[Tensor, dict]:
    """Calibrate per-channel median |V_post_reset| on unlabeled train_ids (t < T-1)."""
    if cache.kind != "train":
        raise ValueError("calibration requires the training cache")
    shared_model.eval()
    ids = _calibration_ids([int(i) for i in cache.train_ids], max_samples=max_samples)
    hidden = shared_model.config.hidden
    chunks: list[np.ndarray] = []

    with torch.autocast(device_type=device.type, enabled=False):
        for offset in range(0, len(ids), batch_size):
            x, _ = _batch(cache, ids[offset : offset + batch_size], device)
            _, out = shared_model.trace(x)
            # Exclude final step t = T-1 (no next carry step)
            abs_v = out.post_reset[:-1].abs().reshape(-1, hidden).cpu().numpy()
            chunks.append(abs_v)

    all_abs = np.concatenate(chunks, axis=0)  # [N*(T-1), hidden]
    medians = np.quantile(all_abs.astype(np.float64), 0.5, axis=0, method="linear")
    knee = np.maximum(medians, _MIN_KNEE).astype(np.float32)
    summary = {
        "n_samples": len(ids),
        "knee_min": float(knee.min()),
        "knee_median": float(np.median(knee)),
        "knee_mean": float(knee.mean()),
        "knee_max": float(knee.max()),
    }
    return torch.from_numpy(knee), summary


@torch.no_grad()
def evaluate_split(
    model: SHDV2Classifier,
    cache: SHDCache,
    ids: list[int],
    batch_size: int,
    device: torch.device,
) -> dict:
    model.eval()
    loss_sum = 0.0
    correct = 0
    with torch.autocast(device_type=device.type, enabled=False):
        for offset in range(0, len(ids), batch_size):
            x, y = _batch(cache, ids[offset : offset + batch_size], device)
            logits = model(x)
            loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
            correct += int((logits.argmax(dim=1) == y).sum().item())
    return {
        "correct": correct,
        "total": len(ids),
        "accuracy": correct / max(len(ids), 1),
        "loss": loss_sum / max(len(ids), 1),
    }


@torch.no_grad()
def diagnose_model(
    model: SHDV2Classifier,
    cache: SHDCache,
    ids: list[int],
    batch_size: int,
    device: torch.device,
) -> dict:
    """Validation-side exposure audit, time-constant breakdown, and mean-preserving mid replay."""
    model.eval()
    hidden = model.config.hidden
    pos_spk, neg_spk, total_spk = 0, 0, 0
    pos_carry = torch.zeros(hidden, dtype=torch.int64)
    neg_carry = torch.zeros(hidden, dtype=torch.int64)
    outer_carry = torch.zeros(hidden, dtype=torch.int64)
    abs_carry_sum = torch.zeros(hidden, dtype=torch.float64)
    total_carry_per_ch = 0

    knee_m = model.neuron.knee_m
    on_correct = 0
    mid_correct = 0
    spike_flips = 0

    # Construct exact mean-preserving mid-retention model:
    # - Without latch f: shared model with beta_mid = 0.5*(beta_1 + beta_2)
    # - With latch f: event model preserving BOTH silent mean and fired mean independently
    b1, b2 = model.neuron.branch_retentions(dtype=torch.float32, fired=False)
    b_mid = (0.5 * (b1 + b2)).clamp(1e-6, 1.0 - 1e-6)
    a_mid = torch.log(b_mid / (1.0 - b_mid))

    if model.neuron.has_latch:
        b1_f, b2_f = model.neuron.branch_retentions(dtype=torch.float32, fired=True)
        b_mid_f = (0.5 * (b1_f + b2_f)).clamp(1e-6, 1.0 - 1e-6)
        f_mid = torch.log(b_mid_f / (1.0 - b_mid_f)) - a_mid
        mid_cfg = V2RunConfig(**{**asdict(model.config), "variant": "event"})
        mid_model = SHDV2Classifier(mid_cfg).to(device)
        mid_model.input.load_state_dict(model.input.state_dict())
        mid_model.head.load_state_dict(model.head.state_dict())
        mid_model.neuron.a.copy_(a_mid)
        assert mid_model.neuron.f is not None
        mid_model.neuron.f.copy_(f_mid)
        mid_model.eval()
    else:
        b1_f, b2_f = None, None
        mid_cfg = V2RunConfig(**{**asdict(model.config), "variant": "shared"})
        mid_model = SHDV2Classifier(mid_cfg).to(device)
        mid_model.input.load_state_dict(model.input.state_dict())
        mid_model.head.load_state_dict(model.head.state_dict())
        mid_model.neuron.a.copy_(a_mid)
        mid_model.eval()

    with torch.autocast(device_type=device.type, enabled=False):
        for offset in range(0, len(ids), batch_size):
            x, y = _batch(cache, ids[offset : offset + batch_size], device)
            logits_on, out_on = model.trace(x)
            logits_mid, out_mid = mid_model.trace(x)

            on_correct += int((logits_on.argmax(dim=1) == y).sum().item())
            mid_correct += int((logits_mid.argmax(dim=1) == y).sum().item())
            spike_flips += int((out_on.spikes != out_mid.spikes).sum().item())

            pos_spk += int((out_on.spikes > 0).sum().item())
            neg_spk += int((out_on.spikes < 0).sum().item())
            total_spk += int(out_on.spikes.numel())

            v = out_on.post_reset[:-1]  # [T-1, B, C]
            pos_carry += (v > 0).sum(dim=(0, 1)).cpu()
            neg_carry += (v < 0).sum(dim=(0, 1)).cpu()
            abs_carry_sum += v.abs().double().sum(dim=(0, 1)).cpu()
            if knee_m is not None:
                outer_carry += (v.abs() > knee_m).sum(dim=(0, 1)).cpu()
            total_carry_per_ch += v.shape[0] * v.shape[1]

    den = max(total_carry_per_ch, 1)
    pos_frac = (pos_carry.double() / den).numpy()
    neg_frac = (neg_carry.double() / den).numpy()
    b1_np = b1.detach().cpu().numpy().astype(np.float64)
    b2_np = b2.detach().cpu().numpy().astype(np.float64)
    bdiff = np.abs(b1_np - b2_np)
    tau1 = -1.0 / np.log(np.clip(b1_np, 1e-6, 1.0 - 1e-6))
    tau2 = -1.0 / np.log(np.clip(b2_np, 1e-6, 1.0 - 1e-6))
    tau_ratio = np.maximum(tau1 / tau2, tau2 / tau1)

    diag = {
        "n_samples": len(ids),
        "on_accuracy": on_correct / max(len(ids), 1),
        "mid_accuracy": mid_correct / max(len(ids), 1),
        "replay_on_minus_mid_pp": 100.0 * (on_correct - mid_correct) / max(len(ids), 1),
        "replay_spike_flip_rate": spike_flips / max(total_spk, 1),
        "spike_rates": {
            "positive": pos_spk / max(total_spk, 1),
            "negative": neg_spk / max(total_spk, 1),
            "silent": (total_spk - pos_spk - neg_spk) / max(total_spk, 1),
        },
        "carry_exposure": {
            "pos_frac_mean": float(pos_frac.mean()),
            "pos_frac_min": float(pos_frac.min()),
            "pos_frac_max": float(pos_frac.max()),
            "neg_frac_mean": float(neg_frac.mean()),
            "abs_v_mean": float((abs_carry_sum / den).mean().item()),
        },
        "retentions": {
            "beta_1_mean": float(b1_np.mean()),
            "beta_2_mean": float(b2_np.mean()),
            "beta_diff_mean": float(bdiff.mean()),
            "beta_diff_max": float(bdiff.max()),
            "tau_ratio_mean": float(tau_ratio.mean()),
            "tau_ratio_max": float(tau_ratio.max()),
            **(
                {
                    "beta_1_fired_mean": float(b1_f.detach().cpu().mean().item()),
                    "beta_2_fired_mean": float(b2_f.detach().cpu().mean().item()),
                    "beta_diff_fired_mean": float((b1_f - b2_f).abs().detach().cpu().mean().item()),
                    "f_mean": float(model.neuron.f.detach().cpu().mean().item()),
                }
                if (b1_f is not None and b2_f is not None and model.neuron.f is not None)
                else {}
            ),
        },
    }
    if knee_m is not None:
        outer_frac = (outer_carry.double() / den).numpy()
        diag["carry_exposure"]["outer_frac_mean"] = float(outer_frac.mean())
        diag["carry_exposure"]["outer_frac_min"] = float(outer_frac.min())
        diag["carry_exposure"]["outer_frac_max"] = float(outer_frac.max())
    return diag


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def train_one(
    config: V2RunConfig,
    cache: SHDCache,
    device: torch.device,
    *,
    knee_m: float | Tensor = 0.5,
    save_dir: Path | None = None,
    clip_foreach: bool | None = None,
) -> tuple[dict, SHDV2Classifier]:
    if cache.kind != "train":
        raise ValueError("training requires the train/val SHD cache")
    t0 = time.perf_counter()
    train_ids = [int(i) for i in cache.train_ids]
    val_ids = [int(i) for i in cache.val_ids]

    model = SHDV2Classifier(config, knee_m=knee_m).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": [*model.input.parameters(), *model.head.parameters()]},
            {"params": model.neuron.parameters(), "weight_decay": 0.0},
        ],
        lr=config.lr,
        weight_decay=config.weight_decay,
        foreach=False,
        fused=False,
    )

    best_acc = -1.0
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    history: list[dict] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        order = _epoch_order(train_ids, config.seed, epoch)
        tr_loss, tr_correct = 0.0, 0
        for offset in range(0, len(order), config.batch_size):
            batch_ids = order[offset : offset + config.batch_size]
            x, y = _batch(cache, batch_ids, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=False):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.clip_grad,
                error_if_nonfinite=True,
                foreach=clip_foreach,
            )
            optimizer.step()
            tr_loss += float(loss.item()) * len(batch_ids)
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())

        val_m = evaluate_split(model, cache, val_ids, config.batch_size, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss / len(train_ids),
                "train_accuracy": tr_correct / len(train_ids),
                "val_loss": val_m["loss"],
                "val_accuracy": val_m["accuracy"],
                "val_correct": val_m["correct"],
            }
        )
        # Earliest-tie selection matching B1
        if val_m["accuracy"] > best_acc:
            best_acc = val_m["accuracy"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    diag = diagnose_model(model, cache, val_ids, config.batch_size, device)
    elapsed = time.perf_counter() - t0

    record = {
        "version": VERSION,
        "config": asdict(config),
        "dataset_fingerprint": cache.fingerprint,
        "device": str(device),
        "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_acc,
        "best_val_correct": history[best_epoch - 1]["val_correct"],
        "diagnostics": diag,
        "elapsed_seconds": elapsed,
        "history": history,
    }
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(config), "best_model": best_state}, save_dir / "best.pt")
        _atomic_write_json(save_dir / "result.json", record)
    return record, model


def main() -> None:
    parser = argparse.ArgumentParser(description="SHD evaluation & diagnosis for PolarLIF v2")
    parser.add_argument("stage", choices=("pilot", "pilot_3c", "formal", "test"))
    parser.add_argument("--cache", type=Path, default=Path("data/shd_train.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/shd-v2"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[100])
    parser.add_argument("--gain", type=float, default=4.0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    cache = load_cache(args.cache)
    if args.stage in ("pilot", "pilot_3c", "formal"):
        if cache.kind != "train":
            raise ValueError(f"{args.stage} stage refuses non-train cache (got {cache.kind!r})")
        is_3c = args.stage == "pilot_3c"
        base_variant = "event" if is_3c else "shared"
        compare_variants = ("magnitude_pwl_latch", "polarity_latch") if is_3c else ("magnitude_pwl", "polarity")
        # Match B1 clip_grad_norm_(foreach=False) cleanly on formal and 3C while keeping cached 2C pilot consistent.
        clip_foreach = False if args.stage in ("pilot_3c", "formal") else None
        code_hashes = {
            "neuron_v2.py": hashlib.sha256((Path(__file__).parent / "neuron_v2.py").read_bytes()).hexdigest(),
            "shd_v2.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        stage_dir = args.out / args.stage
        stage_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict] = []
        for seed in args.seeds:
            # 1. Train base model (shared for 2C, event for 3C) to anchor & calibrate knee_m
            base_dir = stage_dir / f"seed{seed}-{base_variant}"
            base_cfg = V2RunConfig(base_variant, seed=seed, gain=args.gain, epochs=args.epochs)
            if (base_dir / "result.json").exists() and (base_dir / "best.pt").exists():
                base_rec = json.loads((base_dir / "result.json").read_text(encoding="utf-8"))
                ckpt = torch.load(base_dir / "best.pt", map_location="cpu", weights_only=True)
                base_model = SHDV2Classifier(base_cfg).to(device)
                base_model.load_state_dict({k: v.to(device) for k, v in ckpt["best_model"].items()})
                print(f"[seed {seed}] v2:{base_variant:<19} [cached] val_acc={base_rec['best_val_accuracy']*100:5.2f}%", flush=True)
            else:
                base_rec, base_model = train_one(
                    base_cfg, cache, device, save_dir=base_dir, clip_foreach=clip_foreach
                )
                d = base_rec["diagnostics"]
                f_str = f" f={d['retentions']['f_mean']:+.3f}" if "f_mean" in d["retentions"] else ""
                print(
                    f"[seed {seed}] v2:{base_variant:<19} val_acc={base_rec['best_val_accuracy']*100:5.2f}% "
                    f"(ep {base_rec['best_epoch']:>2}) | b={d['retentions']['beta_1_mean']:.3f}{f_str} "
                    f"|V|={d['carry_exposure']['abs_v_mean']:.2f} ({base_rec['elapsed_seconds']:.1f}s)",
                    flush=True,
                )
            rows.append(base_rec)

            # Calibrate per-channel median |V| knee_m from trained base model (train-only, unlabeled)
            cal_path = stage_dir / f"seed{seed}-knee_cal.json"
            if cal_path.exists():
                cal_obj = json.loads(cal_path.read_text(encoding="utf-8"))
                knee_m = torch.tensor(cal_obj["knee_m"], dtype=torch.float32)
            else:
                knee_m, cal_summary = calibrate_knee_from_shared(base_model, cache, device)
                cal_obj = {"seed": seed, "summary": cal_summary, "knee_m": [float(v) for v in knee_m.tolist()]}
                _atomic_write_json(cal_path, cal_obj)

            # 2. Train magnitude & polarity variants
            for variant in compare_variants:
                vdir = stage_dir / f"seed{seed}-{variant}"
                cfg = V2RunConfig(variant, seed=seed, gain=args.gain, epochs=args.epochs)
                if (vdir / "result.json").exists():
                    rec = json.loads((vdir / "result.json").read_text(encoding="utf-8"))
                    print(f"[seed {seed}] v2:{variant:<19} [cached] val_acc={rec['best_val_accuracy']*100:5.2f}%", flush=True)
                else:
                    is_mag = variant in ("magnitude_pwl", "magnitude_pwl_latch")
                    rec, _ = train_one(
                        cfg,
                        cache,
                        device,
                        knee_m=(knee_m if is_mag else 0.5),
                        save_dir=vdir,
                        clip_foreach=clip_foreach,
                    )
                    d = rec["diagnostics"]
                    exp_s = (
                        f"out={d['carry_exposure']['outer_frac_mean']*100:4.1f}%"
                        if is_mag
                        else f"pos={d['carry_exposure']['pos_frac_mean']*100:4.1f}%"
                    )
                    f_str = f" f={d['retentions']['f_mean']:+.3f}" if "f_mean" in d["retentions"] else ""
                    print(
                        f"[seed {seed}] v2:{variant:<19} val_acc={rec['best_val_accuracy']*100:5.2f}% "
                        f"(ep {rec['best_epoch']:>2}) | {exp_s}{f_str} "
                        f"b1={d['retentions']['beta_1_mean']:.3f} b2={d['retentions']['beta_2_mean']:.3f} "
                        f"|db|={d['retentions']['beta_diff_mean']:.3f} tau_r={d['retentions']['tau_ratio_mean']:.2f} "
                        f"replay_drop={d['replay_on_minus_mid_pp']:+.2f}pp ({rec['elapsed_seconds']:.1f}s)",
                        flush=True,
                    )
                rows.append(rec)

        out_summary = stage_dir / f"summary_seeds{'-'.join(map(str, args.seeds))}.json"
        _atomic_write_json(
            out_summary,
            {
                "version": VERSION,
                "stage": args.stage,
                "clip_foreach": clip_foreach,
                "code_sha256": code_hashes,
                "dataset_fingerprint": cache.fingerprint,
                "seeds": args.seeds,
                "results": rows,
            },
        )
        print(f"\nSaved: {out_summary}", flush=True)
    else:
        if cache.kind != "test":
            raise ValueError("test stage requires the official test cache")
        stage_dir = args.out / "formal"
        missing = [
            f"seed{seed}-{variant}"
            for seed in args.seeds
            for variant in ("shared", "magnitude_pwl", "polarity")
            if not (stage_dir / f"seed{seed}-{variant}" / "best.pt").exists()
        ]
        if missing:
            raise FileNotFoundError(f"formal checkpoints incomplete; missing {len(missing)}: {missing[:5]}")
        code_hashes = {
            "neuron_v2.py": hashlib.sha256((Path(__file__).parent / "neuron_v2.py").read_bytes()).hexdigest(),
            "shd_v2.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        test_ids = list(range(len(cache.labels)))
        test_rows = []
        for seed in args.seeds:
            for variant in ("shared", "magnitude_pwl", "polarity"):
                vdir = stage_dir / f"seed{seed}-{variant}"
                ckpt = torch.load(vdir / "best.pt", map_location="cpu", weights_only=True)
                cfg = V2RunConfig(**ckpt["config"])
                knee_arg: float | Tensor = 0.5
                if variant == "magnitude_pwl":
                    cal_obj = json.loads((stage_dir / f"seed{seed}-knee_cal.json").read_text(encoding="utf-8"))
                    knee_arg = torch.tensor(cal_obj["knee_m"], dtype=torch.float32)
                model = SHDV2Classifier(cfg, knee_m=knee_arg).to(device)
                model.load_state_dict({k: v.to(device) for k, v in ckpt["best_model"].items()})
                ev = evaluate_split(model, cache, test_ids, cfg.batch_size, device)
                row = {"seed": seed, "variant": variant, **ev}
                test_rows.append(row)
                print(f"[TEST seed {seed}] v2:{variant:<13} acc={ev['accuracy']*100:5.2f}% ({ev['correct']}/{ev['total']})", flush=True)
        out_test = args.out / f"test_summary_seeds{'-'.join(map(str, args.seeds))}.json"
        _atomic_write_json(
            out_test,
            {
                "version": VERSION,
                "stage": "test",
                "code_sha256": code_hashes,
                "test_fingerprint": cache.fingerprint,
                "seeds": args.seeds,
                "results": test_rows,
            },
        )
        print(f"\nSaved: {out_test}", flush=True)


if __name__ == "__main__":
    main()
