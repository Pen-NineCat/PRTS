"""Interruptible SHD pilot, frozen paired training, and separate test evaluation."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

from ptc_lif.shd_power import StopController, read_power_status


_PILOT_SEEDS = (100, 101, 102)
_FORMAL_SEEDS = tuple(range(10))
_GAINS = (1, 2, 4)
_VARIANTS = ("shared", "event", "polarity")
_SCHEMA = 1


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temp = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _bind(path, value):
    if path.exists():
        if _read_json(path) != value:
            raise ValueError(f"Incompatible settings or data in {path}; choose a different --out")
    else:
        _write_json(path, value)


@contextmanager
def _output_lock(out):
    """An OS lock is released even when the process is killed."""
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".runner.lock"
    with lock.open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot lock {out}; another runner may be using it") from exc
        # Closing the handle releases the lock on both platforms.
        yield


def _run_dir(out, stage, config):
    return out / stage / f"{config.variant}_gain{config.gain:g}_seed{config.seed}"


def _one(out, stage, config, *, cache, device, stop, every):
    from ptc_lif.shd_train import run_training

    run_dir = _run_dir(out, stage, config)
    stamp = run_dir / "status.json"
    if stamp.exists():
        existing = _read_json(stamp)
        if existing.get("status") == "complete":
            if not (run_dir / "latest.pt").is_file():
                raise ValueError(f"Completed run has no checkpoint: {run_dir}")
            return existing
    if stop():
        return None
    print(f"{stage}: {run_dir.name}", flush=True)
    result = run_training(config, cache=cache, run_dir=run_dir, device=device,
                          should_stop=stop, checkpoint_every=every)
    _write_json(stamp, result)
    if result["status"] == "complete":
        print(f"  complete: best validation accuracy={result['best_val_accuracy']:.4f}", flush=True)
        return result
    print(f"  paused after {result['epoch']} complete epochs", flush=True)
    return None


def _collect(out, stage, configs, **options):
    records = []
    for config in configs:
        result = _one(out, stage, config, **options)
        if result is None:
            return None
        records.append(result)
    return records


def _pilot(out, **options):
    from ptc_lif.shd_train import RunConfig

    means = []
    for gain in _GAINS:
        configs = [RunConfig("shared", seed, gain) for seed in _PILOT_SEEDS]
        records = _collect(out, "pilot", configs, **options)
        if records is None:
            return False
        means.append([gain, statistics.mean(row["best_val_accuracy"] for row in records)])
    gain = max(means, key=lambda pair: (pair[1], -pair[0]))[0]
    report = {"selected_gain": gain, "validation_accuracy_by_gain": means}
    _bind(out / "pilot-selection.json", report)
    configs = [RunConfig(variant, seed, gain) for variant in _VARIANTS[1:] for seed in _PILOT_SEEDS]
    if _collect(out, "pilot", configs, **options) is None:
        return False
    _bind(out / "pilot-complete.json", report)
    print(f"Pilot complete; selected gain={gain}. Inspect pilot status.json files before freezing.")
    return True


def _formal(out, *, freeze, **options):
    from ptc_lif.shd_train import RunConfig

    pilot = out / "pilot-complete.json"
    if not pilot.exists():
        raise ValueError("Complete the pilot before freezing the formal runs")
    gain = _read_json(pilot)["selected_gain"]
    configs = [RunConfig(variant, seed, gain) for seed in _FORMAL_SEEDS for variant in _VARIANTS]
    plan = out / "formal-plan.json"
    if not plan.exists() and not freeze:
        raise ValueError("Review pilot firing rates and use --freeze-pilot to start formal runs")
    _bind(plan, [asdict(config) for config in configs])
    records = _collect(out, "formal", configs, **options)
    if records is None:
        return False
    _bind(out / "formal-complete.json", {"runs": len(records), "selected_gain": gain})
    print("Formal training complete; official test data has not been read.")
    return True


def _test(out, *, cache, device, stop):
    from ptc_lif.shd_train import RunConfig, evaluate_test

    if not (out / "formal-complete.json").exists():
        raise ValueError("Complete all formal training runs before official test evaluation")
    configs = [RunConfig(**config) for config in _read_json(out / "formal-plan.json")]
    for config in configs:
        if not (_run_dir(out, "formal", config) / "latest.pt").is_file():
            raise ValueError(f"Formal checkpoint is missing for {config.variant}, seed {config.seed}")
    _bind(out / "test-set.json", {"test_fingerprint": cache.fingerprint})
    results = {seed: {} for seed in _FORMAL_SEEDS}
    for config in configs:
        if stop():
            return False
        run_dir = _run_dir(out, "formal", config)
        report = run_dir / "test.json"
        if report.exists():
            result = _read_json(report)
        else:
            result = evaluate_test(config, cache=cache, run_dir=run_dir, device=device,
                                   should_stop=stop)
            if result.get("status") == "paused":
                return False
            _write_json(report, result)
        results[config.seed][config.variant] = result["accuracy"] * 100
    diffs = [scores["polarity"] - scores["event"] for scores in results.values()]
    mean = statistics.mean(diffs)
    half_width = 2.2621571628540993 * statistics.stdev(diffs) / math.sqrt(len(diffs))
    _write_json(out / "test-summary.json", {
        "per_seed_accuracy_percent": results,
        "polarity_minus_event_pp": {"mean": mean, "ci95": [mean - half_width, mean + half_width]},
        "event_minus_shared_mean_pp": statistics.mean(
            scores["event"] - scores["shared"] for scores in results.values()),
    })
    print("Official test evaluation complete; see test-summary.json.")
    return True


def _run_command(args, stop):
    # cuBLAS must see its deterministic workspace setting before any CUDA work.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from ptc_lif.shd_data import load_cache

    if stop():
        return False
    with _output_lock(args.out):
        testing = args.command == "test"
        if testing and not (args.out / "formal-complete.json").is_file():
            raise ValueError("Complete all formal training before opening the official test cache")
        requested = torch.device(args.device)
        if requested.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable; use --device cpu and a separate --out for a CPU run")
        device = (torch.device("cuda", torch.cuda.current_device())
                  if requested.type == "cuda" and requested.index is None else requested)
        cache = load_cache(args.cache)
        if cache.kind != ("test" if testing else "train"):
            raise ValueError("Use a test cache only with test, and a train cache only with run")
        if (cache.steps, cache.channels) != (140, 700):
            raise ValueError("The SHD CLI requires 140 time steps and 700 input channels")
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        if testing:
            meta = _read_json(args.out / "training-data.json")
            if meta["device"] != str(device):
                raise ValueError("Use the same device as the formal training runs")
            return _test(args.out, cache=cache, device=device, stop=stop)
        _bind(args.out / "training-data.json", {"schema": _SCHEMA,
              "train_fingerprint": cache.fingerprint, "device": str(device)})
        options = dict(cache=cache, device=device, stop=stop, every=args.checkpoint_every)
        if args.stage == "pilot":
            return _pilot(args.out, **options)
        return _formal(args.out, freeze=args.freeze_pilot, **options)


def _positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return value


def _positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _reserve(text):
    value = int(text)
    if not 0 <= value < 100:
        raise argparse.ArgumentTypeError("expected a percent from 0 to 99")
    return value


def _session_arguments(parser):
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/shd"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-minutes", type=_positive_float, help="limit this session, not the run")
    parser.add_argument("--reserve-percent", type=_reserve, default=15,
                        help="pause on battery at or below this level (default: 15)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("power", help="read Windows power/battery status without CUDA")
    prepare = commands.add_parser("prepare", help="convert a local official SHD file; never downloads")
    prepare.add_argument("--source", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument("--kind", required=True, choices=("train", "test"))
    run = commands.add_parser("run", help="resume the requested stage from its saved progress")
    _session_arguments(run)
    run.add_argument("--stage", choices=("pilot", "formal"), required=True)
    run.add_argument("--freeze-pilot", action="store_true", help="approve the pilot for formal runs")
    run.add_argument("--checkpoint-every", type=_positive_int, default=10, metavar="BATCHES")
    _session_arguments(commands.add_parser("test", help="evaluate frozen completed runs, separately"))
    args = parser.parse_args(argv)
    try:
        if args.command == "power":
            print(json.dumps(asdict(read_power_status()), sort_keys=True))
        elif args.command == "prepare":
            from ptc_lif.shd_data import prepare_cache

            cache = prepare_cache(args.source, args.output, kind=args.kind)
            print(f"{cache.kind}: {len(cache.labels)} samples; {cache.dropped_events} events out of window")
        else:
            if args.command == "run" and args.stage == "pilot" and args.freeze_pilot:
                parser.error("--freeze-pilot can only be used with --stage formal")
            stop = StopController(args.max_minutes, args.reserve_percent)
            with stop.signals():
                complete = not stop() and _run_command(args, stop)
            if not complete:
                print(f"Paused: {stop.reason or 'stop requested'}. Repeat the command to resume.")
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(1, f"SHD: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
