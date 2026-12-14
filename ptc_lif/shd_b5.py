"""B5 experiment entry: pilot, formal training/validation, then separate official test."""

import argparse
from contextlib import contextmanager
import ctypes
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time

# cuBLAS must see this before any CUDA work (including unittests calling main).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.nn import functional as F

from . import shd_b5_audit as audits
from .shd import _bind, _output_lock, _positive_float, _positive_int, _read_json, _reserve, _write_json
from .shd_b5_model import B5Classifier
from .shd_b5_train import (B5Config, GATES, MaskedCache, Paused, check_stop, checkpoint_metrics,
                           evaluate, load_model, train)
from .shd_data import load_cache
from .shd_power import StopController
from .shd_train import _epoch_order

PILOT = tuple(B5Config(gate, 100) for gate in GATES)
FORMAL = tuple(B5Config(gate, seed) for seed in range(10) for gate in GATES)
TRAIN_COUNTS = (6931, 1225)
TEST_N = 2264
TRAIN_SHA = "bbabba8dc97af17fdc8dd70a791bfcc3471f1f591df9f4256e7b664abe7eb839"
TEST_SHA = "c5c6434419eee7900cb1f4769b242510124bd41dcc0631f238f2190505dd31f1"
EVENT_FLOOR = 0.25
ROPE = 0.5
SOURCE_FILES = ("ptc_lif/shd_b5.py", "ptc_lif/shd_b5_train.py", "ptc_lif/shd_b5_model.py",
                "ptc_lif/shd_b5_audit.py", "ptc_lif/shd_train.py", "ptc_lif/shd_data.py",
                "ptc_lif/shd_power.py", "ptc_lif/shd.py", "ptc_lif/__init__.py", "ptc_lif/neuron.py",
                "Docs/Plans/SHD_B5_门控机制分离实验方案.md", "uv.lock",
                "Docs/verify_b5_results.py", "Docs/Runbooks/run_shd_b5.ps1",
                "tests/test_shd_b5_model.py", "tests/test_shd_b5_audit.py", "tests/test_shd_b5_runner.py")


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def frozen_settings(device):
    root = Path(__file__).resolve().parent.parent
    return {"version": 1, "sources": {name: digest(root / name) for name in SOURCE_FILES},
            "device": str(device), "gpu": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
            "system": platform.platform(), "python": platform.python_version(),
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "precision": "deterministic FP32, highest, complete BPTT", "pilot": [asdict(c) for c in PILOT],
            "formal": [asdict(c) for c in FORMAL], "event_best_val_floor": EVENT_FLOOR,
            "exposure": {"dataset": "earliest validation-best checkpoint, validation IDs only",
                         "min_cell_count": audits.MIN_CELL_COUNT,
                         "discordance_range": list(audits.DISCORDANCE_RANGE),
                         "min_signed_mass_coverage": audits.MIN_SIGN_MASS_COVERAGE,
                         "threshold_bandwidths": list(audits.THRESHOLD_BANDWIDTHS)},
            "test": {"count": TEST_N, "cache_content_sha256": TEST_SHA,
                     "primary": "spike_sign minus residual_sign", "practical_margin_pp": ROPE}}


def _exact(actual, expected, context):
    if not torch.equal(actual, expected):
        raise RuntimeError(f"B5 exact alignment failed: {context}")


def real_smoke(data, device):
    """One identical real train batch, two standard-row signs, including parameter gradients."""
    configs = [B5Config(gate, 100, reset="standard") for gate in GATES]
    models = [B5Classifier(c).to(device) for c in configs]
    counts = [sum(p.numel() for p in model.parameters()) for model in models]
    if counts != [92436, 92564, 92564]:
        raise RuntimeError(f"unexpected trainable parameter counts: {counts}")
    ids = _epoch_order(list(map(int, data.cache.train_ids)), 100, 1)[:128]
    inputs, labels, _ = data.batch(ids, device, reset="standard")
    for model in models[1:]:
        for name, reference in (("input", models[0].input), ("head", models[0].head)):
            for actual, expected in zip(getattr(model, name).parameters(), reference.parameters()):
                _exact(actual, expected, f"paired init {name}")
    # Nonzero f,d so the standard-row control is not a trivial tie at initialization.
    for model in models[1:]:
        with torch.no_grad():
            model.neuron.f.copy_(torch.linspace(-0.25, 0.25, 128, device=device))
            model.neuron.d.copy_(torch.linspace(0.3, -0.3, 128, device=device))
    snapshots = []
    for model in models[1:]:
        currents, trajectory = model.trace(inputs)
        logits = model.head(trajectory.spikes.mean(dim=0))
        F.cross_entropy(logits, labels).backward()
        snapshots.append(((currents.detach(), *(x.detach() for x in trajectory), logits.detach()),
                          tuple(p.grad for p in model.parameters())))
        del currents, trajectory, logits
    for group in range(2):
        for i, (a, b) in enumerate(zip(snapshots[0][group], snapshots[1][group])):
            _exact(a, b, f"same-batch standard row group {group}, tensor {i}")
            if not a.isfinite().all().item():
                raise RuntimeError("non-finite standard-row smoke")
    del snapshots, models, inputs, labels
    return {"batch_ids": ids, "params_event_spike_sign_residual_sign": counts,
            "standard_row_exact_forward_and_gradients": True, "steps": data.cache.steps}


def run_path(out, stage, config):
    return out / stage / f"seed{config.seed}-{config.gate}"


def _audit_one(out, stage, config, data, device, plan, stop, every):
    directory = run_path(out, stage, config)
    checkpoint = directory / "latest.pt"
    print(f"{stage}/{directory.name}", flush=True)

    def progress(row, state):
        validation = row["validation"]
        seconds = state["active_seconds"]
        print(f"  epoch {row['epoch']:02d}/{config.epochs}: val={validation['correct']}/{validation['n']} "
              f"best={state['best_correct']}@{state['best_epoch']:02d}; active={seconds:.1f}s "
              f"estimated_total={seconds*config.epochs/row['epoch']:.1f}s", flush=True)

    peak_measured = not checkpoint.exists()
    if peak_measured:
        torch.cuda.reset_peak_memory_stats(device)
    try:
        state = train(config, data=data, run_dir=directory, device=device, plan=plan, stop=stop,
                      every=every, progress=progress)
    except Paused:
        raise
    except Exception as exc:
        _write_json(directory / "training-error.json", {"type": type(exc).__name__, "reason": str(exc),
                                                        "observed_utc": datetime.now(timezone.utc).isoformat()})
        raise
    metrics = directory / "training.json"
    if not metrics.exists():
        _write_json(metrics, checkpoint_metrics(state) | {"cuda_peak_allocated_bytes_this_process":
                    torch.cuda.max_memory_allocated(device) if peak_measured else None})
    binding = {"checkpoint_sha256": digest(checkpoint), "training_sha256": digest(metrics),
               "plan_sha256": plan, "config": asdict(config)}
    audit_path = directory / "validation.json"
    replay = stage == "formal" and config.gate != "event"
    if audit_path.exists():
        report = _read_json(audit_path)
        if report["binding"] != binding or (report["replay"] is not None) != replay:
            raise ValueError(f"stale validation artifact: {audit_path}")
    else:
        model = load_model(state["best_model"], config, device)
        with torch.autocast(device_type=device.type, enabled=False):
            report = audits.audit(model, data.batches(data.cache.val_ids, config, device, stop), replay=replay)
        report["binding"] = binding
        if report["baseline"] != {"correct": state["best_correct"], "n": len(data.cache.val_ids)}:
            raise RuntimeError(f"{directory.name}: validation replay did not reproduce selection")
        _write_json(audit_path, report)
    passed = report["exposure"]["passed"]
    print(f"  {stage}/{directory.name}: validation exposure {'PASS' if passed else 'FAIL'}", flush=True)
    return {"config": asdict(config), "best_epoch": state["best_epoch"], "validation": report["baseline"],
            "active_seconds": state["active_seconds"], "exposure_passed": passed,
            "has_replay": replay, "validation_sha256": digest(audit_path), **{
                key: binding[key] for key in ("checkpoint_sha256", "training_sha256")}}


def pilot_decision(rows):
    by_gate = {row["config"]["gate"]: row for row in rows}
    event = by_gate["event"]["validation"]
    floor_passed = event["correct"] / event["n"] >= EVENT_FLOOR
    return {"runs": rows, "event_floor_passed": floor_passed,
            "passed": floor_passed and all(by_gate[gate]["exposure_passed"] for gate in GATES),
            "total_training_active_seconds": sum(row["active_seconds"] for row in rows)}


def _seal_entry(out, stage, config, saved, plan):
    directory = run_path(out, stage, config)
    artifacts = {"checkpoint_sha256": directory / "latest.pt", "training_sha256": directory / "training.json",
                 "validation_sha256": directory / "validation.json"}
    if saved["config"] != asdict(config) or any(digest(path) != saved[key] for key, path in artifacts.items()):
        raise ValueError(f"changed or missing {stage} artifacts: {directory}")
    report = _read_json(artifacts["validation_sha256"])
    training = _read_json(artifacts["training_sha256"])
    required_replay = stage == "formal" and config.gate != "event"
    expected_binding = {"config": asdict(config), "plan_sha256": plan,
                        **{key: saved[key] for key in ("checkpoint_sha256", "training_sha256")}}
    if (report["binding"] != expected_binding or (report["replay"] is not None) != required_replay
            or saved["has_replay"] != required_replay or report["baseline"] != saved["validation"]
            or report["exposure"]["passed"] != saved["exposure_passed"]
            or report["baseline"] != {"correct": training["best_correct"], "n": TRAIN_COUNTS[1]}
            or saved["best_epoch"] != training["best_epoch"]
            or training["epoch"] != config.epochs or training["status"] != "complete"):
        raise ValueError(f"invalid {stage} seal: {directory}")


def _require_pilot(out, plan):
    record = _read_json(out / "pilot-decision.json")
    if len(record["runs"]) != len(PILOT):
        raise ValueError("pilot is not complete")
    for config, saved in zip(PILOT, record["runs"]):
        _seal_entry(out, "pilot", config, saved, plan)
    if record != pilot_decision(record["runs"]) or record["passed"] is not True:
        raise ValueError("pilot exposure or event task floor not passed; formal stage prohibited")


def _test_prerequisites(out, plan):
    _require_pilot(out, plan)
    records = _read_json(out / "formal-complete.json")
    if records["plan_sha256"] != plan or len(records["runs"]) != len(FORMAL):
        raise ValueError("all formal runs, validation audits and replays must finish before test")
    for config, saved in zip(FORMAL, records["runs"]):
        _seal_entry(out, "formal", config, saved, plan)
    if records["all_exposure_passed"] != all(row["exposure_passed"] for row in records["runs"]):
        raise ValueError("inconsistent formal exposure summary")
    return records


def summary(correct, n, all_exposure_passed):
    """Single predeclared inference, with sign-aware practical bounds in pp."""
    if len(correct) != 10 or any(set(row) != set(GATES) for row in correct):
        raise ValueError("summary needs all ten paired seeds and all three gates")
    if n != TEST_N or any(type(count) is not int or not 0 <= count <= n
                          for row in correct for count in row.values()):
        raise ValueError("invalid official test counts")
    def paired(a, b):
        diffs = [(row[a] - row[b]) * 100 / n for row in correct]
        mean = statistics.mean(diffs)
        half = 2.2621571628540993 * statistics.stdev(diffs) / math.sqrt(10)
        return {"per_seed_pp": diffs, "mean_pp": mean, "ci95_pp": [mean - half, mean + half]}
    primary = paired("spike_sign", "residual_sign")
    lo, hi = primary["ci95_pp"]
    if not all_exposure_passed:
        conclusion = "exposure_inadequate_for_mechanism_claim"
    elif lo > ROPE:
        conclusion = "spike_sign_practical_advantage"
    elif hi < -ROPE:
        conclusion = "residual_sign_practical_advantage"
    elif -ROPE < lo <= hi < ROPE:
        conclusion = "approximately_equivalent_in_this_setting"
    else:
        conclusion = "inconclusive_at_preregistered_practical_margin"
    return {"test_n": n, "correct_per_seed_0_to_9": correct, "all_formal_exposure_passed": all_exposure_passed,
            "mean_accuracy_percent": {gate: statistics.mean([row[gate] for row in correct]) * 100 / n for gate in GATES},
            "primary_spike_sign_minus_residual_sign": primary,
            "auxiliary": {f"{gate}_minus_event": paired(gate, "event") for gate in GATES if gate != "event"},
            "statistical_outcome": conclusion}


def _official(args, plan, device, stop):
    formal = _test_prerequisites(args.out, plan)  # Nothing opens the test cache above this line.
    check_stop(stop)
    cache = load_cache(args.cache)
    if cache.kind != "test" or cache.fingerprint != TEST_SHA or len(cache.labels) != TEST_N:
        raise ValueError("not the expected official 2264-item B1 test cache")
    data = MaskedCache(cache)
    _bind(args.out / "test-data.json", {"fingerprint": cache.fingerprint, "mask": data.manifest,
                                      "formal_complete_sha256": digest(args.out / "formal-complete.json")})
    correct = [{} for _ in range(10)]
    for config, sealed in zip(FORMAL, formal["runs"]):
        check_stop(stop)
        directory = run_path(args.out, "formal", config)
        path = directory / "test.json"
        binding = {"checkpoint_sha256": sealed["checkpoint_sha256"],
                   "test_data_sha256": digest(args.out / "test-data.json")}
        if path.exists():
            result = _read_json(path)
        else:
            state = torch.load(directory / "latest.pt", map_location="cpu", weights_only=True)
            model = load_model(state["best_model"], config, device)
            result = evaluate(model, data.batches(range(TEST_N), config, device, stop)) | {"binding": binding}
            _write_json(path, result)
        if result["binding"] != binding or result["n"] != TEST_N:
            raise ValueError(f"changed test artifact: {path}")
        correct[config.seed][config.gate] = result["correct"]
        print(f"test/{directory.name}: {result['correct']}/{result['n']}", flush=True)
    _bind(args.out / "test-summary.json", summary(correct, TEST_N, formal["all_exposure_passed"]))


def run_stage(args, device, stop):
    out = args.out
    check_stop(stop)
    settings = frozen_settings(device)
    plan_path = out / "freeze.json"
    if args.stage == "test":
        if _read_json(plan_path)["settings"] != settings:
            raise ValueError("test environment differs from the frozen plan")
        _official(args, digest(plan_path), device, stop)
        return
    cache = load_cache(args.cache)
    if (cache.kind != "train" or cache.fingerprint != TRAIN_SHA or (cache.steps, cache.channels) != (140, 700)
            or (len(cache.train_ids), len(cache.val_ids)) != TRAIN_COUNTS):
        raise ValueError("B5 requires the exact B1 train/validation cache")
    data = MaskedCache(cache)
    freeze = {"settings": settings, "training_fingerprint": cache.fingerprint, "training_masks": data.manifest}
    # Write the source/data binding before any fit, including the real-data control.
    _bind(plan_path, freeze)
    plan = digest(plan_path)
    smoke_path = out / "standard-smoke.json"
    if not smoke_path.exists():
        if args.stage != "pilot":
            raise ValueError("run the standard-row smoke via pilot first")
        _bind(smoke_path, real_smoke(data, device) | {"plan_sha256": plan})
    smoke = _read_json(smoke_path)
    if smoke["plan_sha256"] != plan or smoke["standard_row_exact_forward_and_gradients"] is not True:
        raise ValueError("standard-row real-batch acceptance is missing or changed")
    if args.stage == "formal":
        _require_pilot(out, plan)
    if args.stage == "pilot":
        rows = [_audit_one(out, "pilot", c, data, device, plan, stop, args.checkpoint_every) for c in PILOT]
        decision = pilot_decision(rows)
        _bind(out / "pilot-decision.json", decision)
        print(f"Pilot {'PASS' if decision['passed'] else 'FAIL'}; "
              f"training active time {decision['total_training_active_seconds']/3600:.3f} h. "
              f"Formal {'eligible' if decision['passed'] else 'prohibited'}.", flush=True)
    else:
        rows = [_audit_one(out, "formal", c, data, device, plan, stop, args.checkpoint_every) for c in FORMAL]
        _bind(out / "formal-complete.json", {"plan_sha256": plan, "runs": rows,
                                            "all_exposure_passed": all(r["exposure_passed"] for r in rows)})
        print("Formal training/validation/replay complete. Test is a separate invocation.", flush=True)


@contextmanager
def _keep_system_awake():
    """Prevent idle sleep during this process, without changing the power plan."""
    if sys.platform == "win32":
        set_state = ctypes.windll.kernel32.SetThreadExecutionState
        if not set_state(0x80000001):  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
            raise OSError("could not request Windows idle-sleep prevention")
        try:
            yield
        finally:
            set_state(0x80000000)
    else:
        yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "formal", "test"))
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", default=Path("results/shd-b5"), type=Path)
    parser.add_argument("--checkpoint-every", default=10, type=_positive_int)
    parser.add_argument("--max-minutes", type=_positive_float)
    parser.add_argument("--reserve-percent", default=15, type=_reserve)
    args = parser.parse_args(argv)
    ctrl = StopController(args.max_minutes, args.reserve_percent)

    def stop():
        return ctrl() or ("PAUSE file present" if (args.out / "PAUSE").exists() else None)

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("the frozen SHD B5 study requires CUDA")
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        with _output_lock(args.out), _keep_system_awake(), ctrl.signals():
            print(f"{args.stage} start UTC {datetime.now(timezone.utc).isoformat()}", flush=True)
            tick = time.monotonic()
            run_stage(args, torch.device("cuda:0"), stop)
            print(f"{args.stage} wall seconds this invocation: {time.monotonic()-tick:.1f}", flush=True)
    except Paused as exc:
        print(f"Paused: {exc}. Repeat the same stage to resume.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
