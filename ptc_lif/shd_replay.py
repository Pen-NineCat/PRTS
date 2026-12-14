"""Validation-only, fixed-checkpoint interventions for the SHD polarity model."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev

from .shd import _FORMAL_SEEDS, _VARIANTS, _bind, _output_lock, _read_json, _run_dir, _session_arguments
from .shd_power import StopController

# Ternary transition tables are ordered [-1, 0, +1] on both axes.
_SIGNS = (-1, 0, 1)
_EDGES = (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128)


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _combine(chunks):
    """Add numeric leaves of equal-shaped lists/dicts without averaging batches."""
    first = chunks[0]
    if isinstance(first, dict):
        return {key: _combine([x[key] for x in chunks]) for key in first}
    if isinstance(first, list):
        return [_combine([x[i] for x in chunks]) for i in range(len(first))]
    return sum(chunks)


def _matrix(before, after):
    import torch

    ids = (before.to(torch.int64) + 1) * 3 + (after.to(torch.int64) + 1)
    return torch.bincount(ids.flatten(), minlength=9).reshape(3, 3)


def _changes(table):
    return {
        'any': sum(table[i][j] for i in range(3) for j in range(3) if i != j),
        'lost_firing': table[0][1] + table[2][1],
        'gained_firing': table[1][0] + table[1][2],
        'sign_reversal': table[0][2] + table[2][0],
    }


def _batch_stats(step, factual, closed, predicted_on, predicted_off, labels):
    import torch

    abs_prev = step.prev_voltage.abs()
    edges = abs_prev.new_tensor(_EDGES)
    bins = torch.bucketize(abs_prev, edges, right=True)
    width = len(_EDGES) + 1
    histogram = torch.bincount(((step.prev_spike.long() + 1) * width + bins).flatten(),
                               minlength=3 * width).reshape(3, width).tolist()
    result = []
    for i, sign in enumerate(_SIGNS):
        mask = step.prev_spike == sign
        on, off = factual.spikes[mask], step.spikes_off[mask]
        transitions = _matrix(on, off).tolist()
        measures = {
            'abs_prev_voltage': abs_prev,
            'prev_voltage': step.prev_voltage,
            'pre_reset': factual.pre_reset,
            'retained_on': step.retained_on,
            'abs_retained_on': step.retained_on.abs(),
            'retained_off': step.retained_off,
            'abs_retained_off': step.retained_off.abs(),
            'delta_u': step.delta_u,
            'abs_delta_u': step.delta_u.abs(),
            'delta_u_squared': step.delta_u.square(),
        }
        sums = torch.stack([x.masked_fill(~mask, 0).sum(dtype=torch.float64)
                            for x in measures.values()]).tolist()
        result.append({'count': sum(histogram[i]), 'histogram_abs_prev': histogram[i],
                       'zero_residual': (mask & (abs_prev == 0)).sum().item(),
                       'sums': dict(zip(measures, sums)), 'spikes_on_to_step_off': transitions})
    right_on, right_off = predicted_on == labels, predicted_off == labels
    return {'branches': result, 'closed': {
        'samples': labels.numel(), 'correct_on': right_on.sum().item(),
        'correct_off': right_off.sum().item(),
        'on_only_correct': (right_on & ~right_off).sum().item(),
        'off_only_correct': (~right_on & right_off).sum().item(),
        'prediction_changes': (predicted_on != predicted_off).sum().item(),
        'spikes_on_to_closed_off': _matrix(factual.spikes, closed.spikes).tolist(),
        'abs_prev_voltage_off_sum': closed.post_reset[:-1].abs().sum(dtype=torch.float64).item(),
        'abs_pre_reset_shift_sum': (factual.pre_reset - closed.pre_reset).abs().sum(dtype=torch.float64).item(),
    }}


def _summarize(raw):
    total = sum(row['count'] for row in raw['branches'])
    branches = []
    for sign, row in zip(_SIGNS, raw['branches']):
        n = row['count']
        table = row['spikes_on_to_step_off']
        if sum(map(sum, table)) != n or sum(row['histogram_abs_prev']) != n:
            raise ValueError('one-step transition and residual counts disagree')
        changes = _changes(table)
        branches.append({'sign': sign, 'occupancy': n / total, 'changes': changes,
                         'change_rate': changes['any'] / n if n else None,
                         'mean': {name: value / n if n else None for name, value in row['sums'].items()}})
    c = raw['closed']
    stats = _changes(c['spikes_on_to_closed_off'])
    if sum(map(sum, c['spikes_on_to_closed_off'])) != total:
        raise ValueError('closed and fixed replay do not cover the same population')
    if c['correct_on'] - c['correct_off'] != c['on_only_correct'] - c['off_only_correct']:
        raise ValueError('closed-loop prediction changes do not reconcile')
    if (branches[1]['changes']['any'] or raw['branches'][1]['sums']['abs_delta_u'] != 0):
        raise ValueError('silence must be unaffected by the one-step intervention')
    return {'neuron_steps': total, 'branches': branches, 'closed': {
        'accuracy_on': c['correct_on'] / c['samples'], 'accuracy_off': c['correct_off'] / c['samples'],
        'on_minus_off_pp': 100 * (c['correct_on'] - c['correct_off']) / c['samples'],
        'prediction_change_rate': c['prediction_changes'] / c['samples'],
        'spike_change_rate': stats['any'] / total, 'spike_changes': stats,
        'mean_abs_prev_voltage_off': c['abs_prev_voltage_off_sum'] / total,
        'mean_abs_pre_reset_shift': c['abs_pre_reset_shift_sum'] / total,
    }}


def _evaluate(state, config, cache, device, stop):
    import torch
    from .replay import replay_one_step
    from .shd_train import _best_model

    model = _best_model(state, device)
    off = deepcopy(model.neuron)
    rows = []
    with torch.no_grad():
        off.d.zero_()
        for offset in range(0, len(cache.val_ids), config.batch_size):
            if stop():
                return None
            inputs, labels = cache.batch(cache.val_ids[offset:offset + config.batch_size], device)
            currents = model.input(inputs)
            factual = model.neuron(currents)
            step = replay_one_step(model.neuron, currents, factual)
            closed = off(currents)
            pred_on = model.head(factual.spikes.mean(dim=0)).argmax(dim=1)
            pred_off = model.head(closed.spikes.mean(dim=0)).argmax(dim=1)
            rows.append(_batch_stats(step, factual, closed, pred_on, pred_off, labels))
        a, f, d = model.neuron.a, model.neuron.f, model.neuron.d
        beta_minus = (a + f - d).sigmoid()
        beta_plus = (a + f + d).sigmoid()
        channels = {'d': d.tolist(), 'beta_minus': beta_minus.tolist(), 'beta_silent': a.sigmoid().tolist(),
                    'beta_plus': beta_plus.tolist(), 'beta_fired_off': (a + f).sigmoid().tolist(),
                    'beta_plus_minus_beta_minus': (beta_plus - beta_minus).tolist()}
    raw = _combine(rows)
    metrics = _summarize(raw)
    if (metrics['neuron_steps'] != len(cache.val_ids) * cache.steps * config.hidden
            or metrics['closed']['accuracy_on'] != state['best_val_accuracy']):
        raise ValueError(f'seed {config.seed}: factual replay does not reproduce checkpoint validation')
    return {'seed': config.seed, 'best_epoch': state['best_epoch'], 'raw': raw,
            'metrics': metrics, 'channels': channels}


def _run(args, stop):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from .shd_data import load_cache
    from .shd_train import RunConfig, _device, _load

    b1, out = args.b1.resolve(), args.out.resolve()
    if b1 == out or b1 in out.parents or out in b1.parents:
        raise ValueError('use a separate, nonoverlapping replay output directory from B1')
    meta = _read_json(b1 / 'training-data.json')
    raw_plan = (b1 / 'formal-plan.json').read_bytes()
    plan = [RunConfig(**row) for row in json.loads(raw_plan)]
    complete = _read_json(b1 / 'formal-complete.json')
    pairs = {(item.seed, item.variant) for item in plan}
    if (pairs != {(seed, kind) for seed in _FORMAL_SEEDS for kind in _VARIANTS}
            or len(plan) != len(pairs) or complete['runs'] != len(plan)
            or any(item.gain != complete['selected_gain'] for item in plan)):
        raise ValueError('B1 formal plan must be complete with all frozen runs')
    configs = sorted((row for row in plan if row.variant == 'polarity'), key=lambda c: c.seed)
    paths = [_run_dir(b1, 'formal', cfg) / 'latest.pt' for cfg in configs]
    device = _device(args.device)
    if str(device) != meta['device']:
        raise ValueError('use the original B1 device to reproduce factual validation')
    cache = load_cache(args.cache)
    if (cache.kind != 'train' or cache.fingerprint != meta['train_fingerprint']
            or not len(cache.val_ids) or (cache.steps, cache.channels) != (140, 700)):
        raise ValueError('use the original B1 training/validation cache; test data is not used')
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    with _output_lock(out):
        fingerprints = [_hash(path) for path in paths]
        _bind(out / 'replay-plan.json', {'schema': 1, 'device': str(device),
              'b1_plan_sha256': hashlib.sha256(raw_plan).hexdigest(), 'train_fingerprint': cache.fingerprint,
              'histogram_abs_prev_edges': list(_EDGES), 'sign_order': list(_SIGNS),
              'checkpoint_sha256_by_seed': {str(c.seed): h for c, h in zip(configs, fingerprints)}})
        rows = []
        for config, path, fingerprint in zip(configs, paths, fingerprints):
            if stop():
                return False
            result_path = out / f'seed{config.seed}.json'
            if result_path.exists():
                row = _read_json(result_path)
                if row['seed'] != config.seed or row['checkpoint_sha256'] != fingerprint:
                    raise ValueError(f'incompatible replay result: {result_path}')
            else:
                state = _load(path, config)
                if (state['epoch'] != config.epochs or state['status'] != 'complete'
                        or state['dataset_fingerprint'] != cache.fingerprint or state['device'] != str(device)):
                    raise ValueError(f'incompatible completed checkpoint: {path}')
                row = _evaluate(state, config, cache, device, stop)
                if row is None:
                    return False
                row['checkpoint_sha256'] = fingerprint
                _bind(result_path, row)
                print(f'Replayed validation for seed {config.seed} (epoch {row["best_epoch"]}).', flush=True)
            rows.append(row)
        if fingerprints != [_hash(path) for path in paths]:
            raise ValueError('B1 checkpoint contents changed during replay')
        pooled = _combine([row['raw'] for row in rows])
        paired = [row['metrics']['closed']['on_minus_off_pp'] for row in rows]
        diff = mean(paired)
        half = 2.2621571628540993 * stdev(paired) / math.sqrt(len(paired))
        _bind(out / 'replay-summary.json', {'raw': pooled, 'metrics': _summarize(pooled),
              'per_seed': [{'seed': row['seed'], 'best_epoch': row['best_epoch'], 'metrics': row['metrics']}
                           for row in rows],
              'closed_on_minus_off_pp': {'mean': diff, 'ci95': [diff - half, diff + half],
                                         'wins': sum(x > 0 for x in paired), 'ties': paired.count(0)}})
        print('Validation replay complete; no official test data was read.', flush=True)
        return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    _session_arguments(parser)
    parser.set_defaults(out=Path('results/shd-replay'))
    parser.add_argument('--b1', type=Path, default=Path('results/shd'), help='read-only B1 results')
    args = parser.parse_args(argv)
    stop = StopController(args.max_minutes, args.reserve_percent)
    try:
        with stop.signals():
            complete = not stop() and _run(args, stop)
        if not complete:
            print(f'Paused: {stop.reason or "stop requested"}. Repeat to resume.', flush=True)
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        parser.exit(1, f'SHD replay: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
