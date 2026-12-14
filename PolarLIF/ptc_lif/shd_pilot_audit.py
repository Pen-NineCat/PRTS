"""Recheck SHD pilot exposure on validation before freezing the formal plan."""

import argparse
import math
import os
from pathlib import Path
import statistics

from .shd import _bind, _GAINS, _PILOT_SEEDS, _read_json, _run_dir, _VARIANTS


# An operational exposure check, not a statistical test or a seed filter.
_MIN_OCCUPANCY = 0.001


def _check_status(row, *, epochs, steps):
    history = row['history']
    if (row['status'] != 'complete' or row['epoch'] != epochs or row['global_step'] != steps
            or len(history) != epochs or any(
                e['epoch'] != i or not 0 <= e['val_accuracy'] <= 1
                or not math.isfinite(e['val_loss']) or not math.isfinite(e['train_loss'])
                for i, e in enumerate(history, start=1))):
        raise ValueError('pilot run is incomplete or has invalid metrics')
    best = max(history, key=lambda e: e['val_accuracy'])
    if (row['best_epoch'], row['best_val_accuracy']) != (best['epoch'], best['val_accuracy']):
        raise ValueError('pilot did not select the earliest validation-best epoch')


def _branch_totals(spikes, residual):
    """Return counts, absolute residual sums and per-channel hits in +, 0, − order."""
    import torch

    # A zero state precedes the first time step. The final spike is never consumed.
    previous = spikes[:-1]
    abs_residual = residual[:-1].abs()
    masks = [previous.eq(sign) for sign in (1, 0, -1)]
    counts = torch.stack([mask.sum() for mask in masks])
    counts[1] += spikes.shape[1] * spikes.shape[2]
    sums = torch.stack([abs_residual.masked_fill(~mask, 0).sum(dtype=torch.float64) for mask in masks])
    hits = torch.stack([mask.any(dim=(0, 1)) for mask in masks])
    hits[1] = True
    return counts, sums, hits


def _exposed(occupancy, mean_abs_residual):
    return (min(occupancy[0], occupancy[2]) >= _MIN_OCCUPANCY
            and all(math.isfinite(r) and r > 0 for r in (mean_abs_residual[0], mean_abs_residual[2])))


def audit_pilot(out, cache):
    """Audit all selected-gain pilot checkpoints; never evaluate an official test split."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch

    from .shd_train import RunConfig, load_best

    if cache.kind != 'train' or not len(cache.train_ids) or not len(cache.val_ids):
        raise ValueError('a train cache with a nonempty validation split is required')
    manifest = _read_json(out / 'training-data.json')
    if manifest['train_fingerprint'] != cache.fingerprint:
        raise ValueError('training cache does not match pilot')
    device = manifest['device']
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')

    def status(config):
        path = _run_dir(out, 'pilot', config)
        row = _read_json(path / 'status.json')
        batches = (len(cache.train_ids) + config.batch_size - 1) // config.batch_size
        try:
            _check_status(row, epochs=config.epochs, steps=batches * config.epochs)
        except ValueError as exc:
            raise ValueError(f'{path.name}: {exc}') from exc
        return path, row

    pilot = _read_json(out / 'pilot-complete.json')
    grid = {g: [status(RunConfig('shared', seed, g))[1]['best_val_accuracy']
                for seed in _PILOT_SEEDS] for g in _GAINS}
    means = [[g, statistics.mean(grid[g])] for g in _GAINS]
    gain = max(means, key=lambda pair: (pair[1], -pair[0]))[0]
    expected = {'selected_gain': gain, 'validation_accuracy_by_gain': means}
    if pilot != expected or _read_json(out / 'pilot-selection.json') != expected:
        raise ValueError('pilot selection does not match the shared gain grid')

    ids = cache.val_ids
    records = []
    with torch.no_grad():
        for variant in _VARIANTS:
            for seed in _PILOT_SEEDS:
                config = RunConfig(variant, seed, gain)
                path, row = status(config)
                model = load_best(path, device=device)
                counts = torch.zeros(3, device=device, dtype=torch.int64)
                sums = torch.zeros(3, device=device, dtype=torch.float64)
                hits = torch.zeros(3, config.hidden, device=device, dtype=torch.bool)
                correct = 0
                for offset in range(0, len(ids), config.batch_size):
                    x, y = cache.batch(ids[offset:offset + config.batch_size], device)
                    state = model.neuron(model.input(x))
                    logits = model.head(state.spikes.mean(dim=0))
                    correct += (logits.argmax(dim=1) == y).sum().item()
                    batch_counts, batch_sums, batch_hits = _branch_totals(state.spikes, state.post_reset)
                    counts += batch_counts
                    sums += batch_sums
                    hits |= batch_hits
                n = counts.tolist()
                population = len(ids) * config.hidden * cache.steps
                if sum(n) != population or correct / len(ids) != row['best_val_accuracy']:
                    raise ValueError(f'{path.name}: validation reproduction does not match pilot')
                occupancy = [a / population for a in n]
                mean_abs = [a / k if k else 0.0 for a, k in zip(sums.tolist(), n)]
                records.append(dict(variant=variant, seed=seed, best_epoch=row['best_epoch'],
                                    val_accuracy=row['best_val_accuracy'], occupancy=occupancy,
                                    mean_abs_residual=mean_abs, channels_with_hits=hits.sum(dim=1).tolist(),
                                    exposed=_exposed(occupancy, mean_abs)))
    return dict(selected_gain=gain, shared_gain_grid={str(g): scores for g, scores in grid.items()},
                occupancy_order=['positive', 'silent', 'negative'], min_occupancy=_MIN_OCCUPANCY,
                records=records, eligible_for_freeze=all(row['exposed'] for row in records))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results/shd'))
    args = parser.parse_args(argv)
    if not (args.out / 'pilot-complete.json').is_file():
        parser.error('complete the pilot before opening the training cache for audit')

    from .shd_data import load_cache

    try:
        report = audit_pilot(args.out, load_cache(args.cache))
        _bind(args.out / 'pilot-audit.json', report)
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'SHD pilot audit: {exc}\n')
    if not report['eligible_for_freeze']:
        print('Pilot exposure insufficient; inspect pilot-audit.json and do not freeze.')
        return 2
    print('Pilot exposure check passed; see pilot-audit.json.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
