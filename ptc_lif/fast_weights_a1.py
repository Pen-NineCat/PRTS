"""Run the fixed A1 synthetic fast-weight protocol on CPU (no training/data)."""

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .fast_weights_batch import append_readout, recall_batched

LOADS = (8, 32, 64, 128)
D_KEY, D_VALUE, ACTIVE = 64, 16, 8
EPISODES, RESAMPLES, BATCH_SIZE, THREADS = 1024, 5000, 64, 2
GENERATION_SEED, BOOTSTRAP_SEED = 2026, 2027
TIE_ATOL = 1e-12
ENCODINGS = ("binary", "ternary", "unsigned")
RULES = ("add", "delta")
GROUPS = ("all", "rewritten", "untouched")
METRICS = ("top1", "squared_l2")
BUCKETS = ("all", "negative", "zero", "positive")
SIMILARITY_UNITS = np.arange(-8, 9, dtype=np.int64)
PRIMARY = "n32_overwrite"


@dataclass(frozen=True)
class Episodes:
    keys: np.ndarray
    write_ids: np.ndarray
    write_labels: np.ndarray
    targets: np.ndarray
    rewritten: np.ndarray
    probe_ids: np.ndarray
    probe_labels: np.ndarray


def _rng(seed, *parts):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, *parts])))


def scenario_name(n_keys, overwrite):
    return f"n{n_keys}_{'overwrite' if overwrite else 'once'}"


def generate_episodes(n_keys: int, overwrite: bool, episodes: int) -> Episodes:
    """Use a uniform signed support; reject only identical raw keys per episode."""
    if not 2 <= n_keys <= max(LOADS) or episodes < 1:
        raise ValueError("expected 2–128 keys and at least one episode")
    base = _rng(GENERATION_SEED, n_keys, int(overwrite), 0)
    probe = _rng(GENERATION_SEED, n_keys, int(overwrite), 1)
    n_extra = n_keys // 2 if overwrite else 0
    keys = np.zeros((episodes, n_keys, D_KEY), dtype=np.int8)
    write_ids = np.empty((episodes, n_keys + n_extra), dtype=np.int64)
    write_labels = np.empty_like(write_ids)
    targets = np.empty((episodes, n_keys), dtype=np.int64)
    rewritten = np.zeros_like(targets, dtype=bool)
    probe_ids = np.empty(episodes, dtype=np.int64)
    probe_labels = np.empty_like(probe_ids)
    for ep in range(episodes):
        seen = set()
        for key in keys[ep]:
            while True:
                support = base.choice(D_KEY, ACTIVE, replace=False)
                positive, negative = support[: ACTIVE // 2], support[ACTIVE // 2 :]
                signature = (tuple(sorted(positive)), tuple(sorted(negative)))
                if signature not in seen:
                    seen.add(signature)
                    key[positive], key[negative] = 1, -1
                    break
        write_ids[ep, :n_keys] = np.arange(n_keys)
        write_labels[ep, :n_keys] = base.integers(D_VALUE, size=n_keys)
        targets[ep] = write_labels[ep, :n_keys]
        if overwrite:
            updated = base.choice(n_keys, n_extra, replace=False)
            new = (targets[ep, updated] + base.integers(1, D_VALUE, size=n_extra)) % D_VALUE
            write_ids[ep, n_keys:] = updated
            write_labels[ep, n_keys:] = targets[ep, updated] = new
            rewritten[ep, updated] = True
        probe_ids[ep] = probe.integers(n_keys)
        probe_labels[ep] = (targets[ep, probe_ids[ep]] + probe.integers(1, D_VALUE)) % D_VALUE
    return Episodes(keys, write_ids, write_labels, targets, rewritten, probe_ids, probe_labels)


def _similarity_units(keys, encoding):
    # The integer Gram numerator avoids rounding in both collision and sign counts.
    encoded = {"binary": lambda x: x.gt(0), "ternary": lambda x: x,
               "unsigned": lambda x: x.abs()}[encoding](keys).double()
    dot = (encoded @ encoded.transpose(1, 2)).to(torch.int64)
    return dot * (2 if encoding == "binary" else 1)


def _top1(predictions):
    maxima = predictions.amax(dim=-1, keepdim=True)
    return (predictions >= maxima - TIE_ATOL).to(torch.int8).argmax(dim=-1)


@torch.inference_mode()
def measure(episodes: Episodes, *, batch_size: int = BATCH_SIZE) -> dict[str, np.ndarray]:
    total, n_keys, _ = episodes.keys.shape
    metrics = np.full((total, len(ENCODINGS), len(RULES), len(GROUPS), len(METRICS)), np.nan)
    probe_sums = np.zeros((total, len(ENCODINGS), len(RULES), len(BUCKETS)))
    probe_counts = np.zeros((total, len(ENCODINGS), len(BUCKETS)), dtype=np.int64)
    histogram = np.zeros((len(ENCODINGS), len(SIMILARITY_UNITS)), dtype=np.int64)
    collision_keys = np.zeros((total, len(ENCODINGS)), dtype=np.int64)
    first, second = torch.triu_indices(n_keys, n_keys, offset=1)
    identity = torch.eye(n_keys, dtype=torch.bool)
    labels = torch.eye(D_VALUE, dtype=torch.float64)
    for start in range(0, total, batch_size):
        batch = slice(start, start + batch_size)
        keys = torch.from_numpy(episodes.keys[batch])
        batch_ids = torch.arange(len(keys))
        write_keys = keys[batch_ids[:, None], episodes.write_ids[batch]]
        write_values = labels[episodes.write_labels[batch]]
        target_ids = torch.from_numpy(episodes.targets[batch])
        target_values = labels[target_ids]
        rewritten = torch.from_numpy(episodes.rewritten[batch])
        group_masks = (torch.ones_like(rewritten), rewritten, ~rewritten)
        group_counts = [mask.sum(dim=-1) for mask in group_masks]
        p_ids = torch.from_numpy(episodes.probe_ids[batch])
        p_values = labels[episodes.probe_labels[batch]]
        retained = torch.arange(n_keys)[None, :] != p_ids[:, None]
        for e, encoding in enumerate(ENCODINGS):
            gram = _similarity_units(keys, encoding)
            pair_units = gram[:, first, second].numpy()
            histogram[e] += np.bincount((pair_units + 8).ravel(), minlength=17)
            collision_keys[batch, e] = ((gram == 8) & ~identity).any(dim=-1).sum(dim=-1).numpy()
            p_sim = gram[batch_ids, p_ids]
            masks = (retained, retained & (p_sim < 0), retained & (p_sim == 0), retained & (p_sim > 0))
            for k, mask in enumerate(masks):
                probe_counts[batch, e, k] = mask.sum(dim=-1).numpy()
            for r, rule in enumerate(RULES):
                read = recall_batched(write_keys, write_values, keys, encoding=encoding, rule=rule)
                correct = _top1(read).eq(target_ids)
                error = (read - target_values).square().sum(dim=-1)
                for g, (mask, count) in enumerate(zip(group_masks, group_counts, strict=True)):
                    # Absent groups yield NaN, not an artificial zero measurement.
                    metrics[batch, e, r, g, 0] = (correct.logical_and(mask).sum(dim=-1).double() / count).numpy()
                    metrics[batch, e, r, g, 1] = (error.masked_fill(~mask, 0).sum(dim=-1) / count).numpy()
                after = append_readout(read, p_sim.double() / 8, p_ids, p_values, rule=rule)
                change = (after - target_values).square().sum(dim=-1) - error
                for k, mask in enumerate(masks):
                    probe_sums[batch, e, r, k] = change.masked_fill(~mask, 0).sum(dim=-1).numpy()
    return {"metrics": metrics, "probe_sums": probe_sums, "probe_counts": probe_counts,
            "similarity_hist": histogram, "collision_keys": collision_keys}


def paired_effects(metrics):
    """Per-episode M=-squared L2 effects; positive means a reduction in error."""
    error = metrics[:, :, :, 0, 1]
    gain = error[:, :, 0] - error[:, :, 1]
    return {
        "interaction": gain[:, 1] - gain[:, 0],
        "ternary_delta_gain": gain[:, 1],
        "binary_delta_gain": gain[:, 0],
        "unsigned_delta_gain": gain[:, 2],
        "ternary_over_unsigned_add": error[:, 2, 0] - error[:, 1, 0],
        "ternary_over_unsigned_delta": error[:, 2, 1] - error[:, 1, 1],
    }


def bootstrap(effects, n_keys, overwrite, *, resamples=RESAMPLES):
    samples = np.column_stack(tuple(effects.values()))
    means = np.empty((resamples, samples.shape[1]))
    rng = _rng(BOOTSTRAP_SEED, n_keys, int(overwrite))
    for i in range(0, resamples, 200):
        dst = means[i : i + 200]
        ids = rng.integers(len(samples), size=(len(dst), len(samples)))
        dst[:] = samples[ids].mean(axis=1)
    point = samples.mean(axis=0)
    lo, hi = np.quantile(means, (0.025, 0.975), axis=0)
    return {k: {"mean": float(point[i]), "ci95": [float(lo[i]), float(hi[i])]}
            for i, k in enumerate(effects)}


def summarize(arrays, n_keys, overwrite):
    metrics = arrays["metrics"]
    total = len(metrics)
    cells = {}
    geometry = {}
    for e, encoding in enumerate(ENCODINGS):
        hist = arrays["similarity_hist"][e]
        pairs = int(hist.sum())
        keys_in_collisions = int(arrays["collision_keys"][:, e].sum())
        geometry[encoding] = {
            "histogram": hist.tolist(), "pairs": pairs, "collision_pairs": int(hist[-1]),
            "collision_pair_rate": float(hist[-1] / pairs), "keys_in_collisions": keys_in_collisions,
            "collision_key_rate": keys_in_collisions / (total * n_keys),
            "mean_similarity": float(SIMILARITY_UNITS @ hist / (8 * pairs)),
            "mean_abs_similarity": float(np.abs(SIMILARITY_UNITS) @ hist / (8 * pairs)),
        }
        for r, rule in enumerate(RULES):
            cells[f"{encoding}/{rule}"] = {
                "recall": {group: dict(zip(METRICS, metrics[:, e, r, g].mean(axis=0).tolist(), strict=True))
                           for g, group in enumerate(GROUPS) if overwrite or group != "rewritten"},
                "append_probe": {},
            }
            for b, bucket in enumerate(BUCKETS):
                count = int(arrays["probe_counts"][:, e, b].sum())
                delta = float(arrays["probe_sums"][:, e, r, b].sum())
                cells[f"{encoding}/{rule}"]["append_probe"][bucket] = {
                    "query_count": count, "mean_squared_l2_change": delta / count if count else None,
                }
    return {"n_keys": n_keys, "overwrite": overwrite, "episodes": total, "cells": cells,
            "geometry": geometry, "effects": bootstrap(paired_effects(metrics), n_keys, overwrite)}


def _replace_file(path, emit):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        try:
            emit(stream)
            stream.close()
            os.replace(temp, path)
        finally:
            if temp.exists():
                stream.close()
                temp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=Path("results/fast-weights-a1"), type=Path)
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    artifact_arrays = {}
    for n_keys in LOADS:
        for overwrite in (False, True):
            name = scenario_name(n_keys, overwrite)
            episodes = generate_episodes(n_keys, overwrite, EPISODES)
            arrays = measure(episodes)
            results[name] = summarize(arrays, n_keys, overwrite)
            artifact_arrays.update({f"{name}__{key}": val for key, val in arrays.items()})
            effect = results[name]["effects"]["interaction"]
            print(f"{name}: interaction {effect['mean']:+.6f} (95% interval {effect['ci95']})", flush=True)
    artifact = args.output / "episodes.npz"
    _replace_file(artifact, lambda stream: np.savez_compressed(stream, **artifact_arrays))
    summary = {
        "schema_version": 1, "primary": PRIMARY, "protocol": {
            "loads": LOADS, "episodes_per_config": EPISODES, "key_width": D_KEY,
            "value_width": D_VALUE, "positive_per_key": ACTIVE // 2, "negative_per_key": ACTIVE // 2,
            "generation_seed": GENERATION_SEED, "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": RESAMPLES, "tie_atol": TIE_ATOL,
            "encodings": ENCODINGS, "rules": RULES, "groups": GROUPS, "metrics": METRICS,
            "probe_buckets": BUCKETS, "similarity_bins": (SIMILARITY_UNITS / 8).tolist(),
        },
        "runtime": {"device": "cpu", "dtype": "float64", "torch": str(torch.__version__),
                    "numpy": np.__version__, "batch_size": BATCH_SIZE, "threads": THREADS},
        "episodes_artifact": {"path": artifact.name, "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()},
        "scenarios": results,
    }
    encoded = (json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    _replace_file(args.output / "summary.json", lambda stream: stream.write(encoded))


if __name__ == "__main__":
    main()
