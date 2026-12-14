"""B3-R: validation-only mean-preserving replay of frozen SHD checkpoints."""

import argparse
from copy import deepcopy
import hashlib
import math
import os
from pathlib import Path
import platform
from statistics import mean, stdev
from time import perf_counter
from typing import NamedTuple

from .shd import (_FORMAL_SEEDS, _VARIANTS, _bind, _output_lock, _positive_float,
                  _read_json, _reserve, _run_dir)
from .shd_power import StopController

WINDOWS = ((20, 34), (63, 77), (106, 120))
POST_STEPS = 20
THRESHOLD_EDGES = (0.125, 0.5, 1.0)
SIGN_ORDER = (-1, 0, 1)
SCHEMA = 1


class FixedReplay(NamedTuple):
    prev_voltage: object
    prev_spike: object
    mid: object
    d0: object
    retained_delta_mid: object
    retained_delta_d0: object


def _spike(potential):
    return (potential >= 1).to(potential.dtype) - (potential <= -1).to(potential.dtype)


def _gate_parameters(neuron, currents):
    if neuron.variant != 'polarity' or neuron.reset != 'soft':
        raise ValueError('B3-R requires the original soft-reset polarity neuron')
    if (currents.ndim < 2 or currents.shape[0] < 1 or currents.shape[-1] != neuron.channels
            or not currents.is_floating_point()):
        raise ValueError('expected nonempty floating-point currents [time, ..., channels]')
    return tuple(p.detach().to(dtype=currents.dtype) for p in (neuron.a, neuron.f, neuron.d))


def _rates_like(state, a, f, d):
    """Use the original per-step tensor shape even for constant branches."""
    import torch

    zero = torch.zeros_like(state)
    fired = a + f * torch.ones_like(state)
    return ((a + f * zero + d * zero).sigmoid(), (fired + d).sigmoid(),
            (fired - d).sigmoid())


def _same(left, right):
    import torch

    return all(torch.equal(a, b) for a, b in zip(left, right, strict=True))


def replay_one_step(neuron, currents, factual):
    """Replay mid/d0 with the previous factual state; exactly reconstruct on.

    Retained displacement is computed before adding current (B2 convention).
    The resulting pre-reset potentials also permit the realized FP displacement.
    """
    import torch
    from .neuron import PTCLIFOutput

    a, f, d = _gate_parameters(neuron, currents)
    layout = currents.shape, currents.dtype, currents.device
    if any((x.shape, x.dtype, x.device) != layout for x in factual):
        raise ValueError('factual trajectory must match currents')
    with torch.no_grad():
        zero = torch.zeros_like(currents[:1])
        vol = torch.cat((zero, factual.post_reset[:-1]))
        prev = torch.cat((zero, factual.spikes[:-1]))
        beta0, plus, minus = _rates_like(vol[0], a, f, d)
        mid_beta = (plus + minus) * 0.5
        on, mid, d0, mid_delta, d0_delta = [], [], [], [], []
        for current, voltage, spike in zip(currents, vol, prev, strict=True):
            event = a + f * spike.abs()
            beta_on = (event + d * spike).sigmoid()
            beta_mid = torch.where(spike == 0, beta0, mid_beta)
            beta_d0 = event.sigmoid()
            on.append(beta_on * voltage + current)
            mid.append(beta_mid * voltage + current)
            d0.append(beta_d0 * voltage + current)
            mid_delta.append((beta_on - beta_mid) * voltage)
            d0_delta.append((beta_on - beta_d0) * voltage)

        def trajectory(pre):
            pre = torch.stack(pre)
            spikes = _spike(pre)
            return PTCLIFOutput(pre, pre - spikes, spikes)

        if not _same(trajectory(on), factual):
            raise ValueError('did not exactly reconstruct the original pre-reset, residual and spikes')
        mid, d0 = trajectory(mid), trajectory(d0)
        mid_delta, d0_delta = torch.stack(mid_delta), torch.stack(d0_delta)
        unchanged = (prev == 0) | (vol == 0)
        for other, delta in ((mid, mid_delta), (d0, d0_delta)):
            if (((factual.pre_reset != other.pre_reset) | (delta != 0)) & unchanged).any().item():
                raise ValueError('fixed-state replay moved silence or a zero residual')
        return FixedReplay(vol, prev, mid, d0, mid_delta, d0_delta)


def replay_window(neuron, currents, window, *, factual=None):
    """Use mid in [start,end), then restore the original gate on the live state."""
    import torch
    from .neuron import PTCLIFOutput

    a, f, d = _gate_parameters(neuron, currents)
    start, end = window
    if not (0 <= start <= end <= len(currents)):
        raise ValueError('invalid half-open intervention window')
    with torch.no_grad():
        if start == end:
            return neuron(currents) if factual is None else factual
        # The identical prefix can be reused exactly; no state from the original
        # trajectory at or after the first intervention is copied back in.
        if start and factual is not None:
            voltage, prev = factual.post_reset[start - 1], factual.spikes[start - 1]
            first = start
        else:
            voltage = torch.zeros_like(currents[0])
            prev, first = torch.zeros_like(voltage), 0
        beta0, plus, minus = _rates_like(voltage, a, f, d)
        mid_beta = (plus + minus) * 0.5
        pre, post, spikes = [], [], []
        for t in range(first, len(currents)):
            if start <= t < end:
                beta = torch.where(prev == 0, beta0, mid_beta)
            else:
                beta = (a + f * prev.abs() + d * prev).sigmoid()
            potential = beta * voltage + currents[t]
            prev = _spike(potential)
            voltage = potential - prev
            pre.append(potential)
            post.append(voltage)
            spikes.append(prev)
        arrays = tuple(torch.stack(items) for items in (pre, post, spikes))
        if first:
            arrays = tuple(torch.cat((x[:first], y)) for x, y in zip(factual, arrays, strict=True))
        return PTCLIFOutput(*arrays)


def _edge_bins(potential):
    import torch

    distance = (potential.abs() - 1).abs().contiguous()
    return torch.bucketize(distance, potential.new_tensor(THRESHOLD_EDGES), right=True)


def _count(mask):
    return mask.sum().item()


def _sum(tensor):
    import torch

    return tensor.sum(dtype=torch.float64).item()


def _fixed_stats(factual, fixed, bins):
    import torch

    num_bins = len(THRESHOLD_EDGES) + 1
    groups = (fixed.prev_spike.long() + 1) * num_bins + bins
    result = {}
    old = (factual.spikes.long() + 1) * 3
    for key, alternate, delta in (('mid', fixed.mid, fixed.retained_delta_mid),
                                  ('d0', fixed.d0, fixed.retained_delta_d0)):
        transition_ids = groups * 9 + old + alternate.spikes.long() + 1
        matrices = torch.bincount(transition_ids.flatten(), minlength=3 * num_bins * 9)
        matrices = matrices.reshape(3, num_bins, 3, 3).tolist()
        realized = factual.pre_reset - alternate.pre_reset
        measures = (delta, delta.abs(), realized, realized.abs())
        branches = []
        for branch in range(3):
            branch_rows = []
            for bin_id, matrix in enumerate(matrices[branch]):
                mask = groups == branch * num_bins + bin_id
                sums = torch.stack([x.masked_fill(~mask, 0).sum(dtype=torch.float64)
                                    for x in measures]).tolist()
                branch_rows.append(dict(zip(('retained_delta_sum', 'abs_retained_delta_sum',
                                              'realized_delta_sum', 'abs_realized_delta_sum'), sums),
                                        positions=sum(map(sum, matrix)), transition=matrix))
            branches.append(branch_rows)
        result[key] = branches
    return result


def _head_stats(logits, labels):
    pred = logits.argmax(dim=1)
    # Mask only the true class when finding the largest alternative.
    largest_other = logits.scatter(1, labels[:, None], -float('inf')).amax(dim=1)
    margin = logits.gather(1, labels[:, None]).squeeze(1).double() - largest_other.double()
    return pred, margin


def _readout_stats(readout, labels, baseline=None):
    pred, margin = readout
    result = {'samples': labels.numel(), 'correct': _count(pred == labels), 'margin_sum': _sum(margin)}
    if baseline is not None:
        pred_on, margin_on = baseline
        difference = margin - margin_on
        result.update(prediction_changes=_count(pred != pred_on), margin_shift_sum=_sum(difference),
                      abs_margin_shift_sum=_sum(difference.abs()))
    return result


def _dynamic_stats(on, alt, region=slice(None), *, by_step=False):
    import torch

    spikes = on.spikes[region] != alt.spikes[region]
    pre = (on.pre_reset[region] - alt.pre_reset[region]).abs()
    post = (on.post_reset[region] - alt.post_reset[region]).abs()
    if by_step:
        flat = [x.flatten(1) for x in (spikes, pre, post)]
        return [{'positions': flat[0].shape[1], 'spike_changes': n,
                 'abs_pre_reset_shift_sum': u, 'abs_post_reset_shift_sum': v}
                for n, u, v in zip(flat[0].sum(dim=1).tolist(),
                                   flat[1].sum(dim=1, dtype=torch.float64).tolist(),
                                   flat[2].sum(dim=1, dtype=torch.float64).tolist(), strict=True)]
    return {'positions': spikes.numel(), 'spike_changes': _count(spikes),
            'abs_pre_reset_shift_sum': _sum(pre), 'abs_post_reset_shift_sum': _sum(post)}


def _exposure(spikes, voltage):
    return {name: {'fired': _count(spikes == sign),
                   'nonzero_residual': _count((spikes == sign) & (voltage != 0))}
            for name, sign in (('negative', -1), ('positive', 1))}


def _window_stats(model, currents, labels, factual, fixed, logits_on, readout_on, window):
    import torch
    from torch.nn.functional import linear

    start, end = window
    inside, after = slice(start, end), slice(end, None)
    alternate = replay_window(model.neuron, currents, window, factual=factual)
    if not all(torch.equal(a[:start], b[:start]) and torch.equal(a[start], c[start])
               for a, b, c in zip(alternate, factual, fixed.mid, strict=True)):
        raise ValueError('window prefix or first intervention step did not match')
    fixed_spikes = factual.spikes.clone()
    fixed_spikes[inside] = fixed.mid.spikes[inside]
    logits_closed = model.head(alternate.spikes.mean(dim=0))
    logits_fixed = model.head(fixed_spikes.mean(dim=0))
    delta_spikes = alternate.spikes - factual.spikes
    w_in = linear(delta_spikes[inside].sum(dim=0) / len(currents), model.head.weight)
    w_after = linear(delta_spikes[after].sum(dim=0) / len(currents), model.head.weight)
    actual = logits_closed.double() - logits_on.double()
    reconstructed = w_in.double() + w_after.double()
    if not torch.allclose(reconstructed, actual, rtol=2e-5, atol=2e-5):
        raise ValueError('window logit decomposition did not reconstruct the complete readout')

    live_spike = torch.cat((torch.zeros_like(alternate.spikes[:1]), alternate.spikes[:-1]))[inside]
    live_voltage = torch.cat((torch.zeros_like(alternate.post_reset[:1]), alternate.post_reset[:-1]))[inside]
    return {
        'closed_readout': _readout_stats(_head_stats(logits_closed, labels), labels, readout_on),
        'fixed_readout': _readout_stats(_head_stats(logits_fixed, labels), labels, readout_on),
        'closed_inside': _dynamic_stats(factual, alternate, inside),
        'closed_after': _dynamic_stats(factual, alternate, after),
        'fixed_inside': _dynamic_stats(factual, fixed.mid, inside),
        'after_by_step': _dynamic_stats(factual, alternate, slice(end, end + POST_STEPS), by_step=True),
        'factual_exposure_inside': _exposure(fixed.prev_spike[inside], fixed.prev_voltage[inside]),
        'closed_exposure_inside': _exposure(live_spike, live_voltage),
        'logit_decomposition': {
            'entries': actual.numel(), 'max_abs_reconstruction_error': (reconstructed - actual).abs().max().item(),
            **{key: {'sum': _sum(part), 'abs_sum': _sum(part.abs())}
               for key, part in (('inside', w_in), ('after', w_after), ('actual', actual))},
        },
    }


def _batch_stats(model, inputs, labels, off, windows):
    import torch

    currents = model.input(inputs)
    factual = model.neuron(currents)
    fixed = replay_one_step(model.neuron, currents, factual)
    mid = replay_window(model.neuron, currents, (0, len(currents)))
    d0 = off(currents)
    logits_on = model.head(factual.spikes.mean(dim=0))
    readout_on = _head_stats(logits_on, labels)
    readout_mid = _head_stats(model.head(mid.spikes.mean(dim=0)), labels)
    readout_d0 = _head_stats(model.head(d0.spikes.mean(dim=0)), labels)
    if not torch.isfinite(logits_on).all().item():
        raise ValueError('non-finite original logits')
    return {
        'fixed': _fixed_stats(factual, fixed, _edge_bins(factual.pre_reset)),
        'closed': {
            'on': _readout_stats(readout_on, labels),
            'mid': {'readout': _readout_stats(readout_mid, labels, readout_on),
                    'dynamics': _dynamic_stats(factual, mid)},
            'd0': {'readout': _readout_stats(readout_d0, labels, readout_on),
                   'dynamics': _dynamic_stats(factual, d0)},
            'mid_to_d0': {'readout': _readout_stats(readout_d0, labels, readout_mid),
                          'dynamics': _dynamic_stats(mid, d0)},
        },
        'windows': [_window_stats(model, currents, labels, factual, fixed, logits_on, readout_on, win)
                    for win in windows],
    }


def _pool(records):
    """Combine raw counts/sums, never average already-normalized batches."""
    first = records[0]
    if isinstance(first, dict):
        return {key: (max(row[key] for row in records) if key == 'max_abs_reconstruction_error'
                      else _pool([row[key] for row in records])) for key in first}
    if isinstance(first, list):
        return [_pool(list(items)) for items in zip(*records, strict=True)]
    return sum(records)


def _evaluate(state, config, cache, device, stop, *, windows=WINDOWS):
    import torch
    from .shd_train import _batch, _best_model

    rows = []
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        model = _best_model(state, device)
        off = deepcopy(model.neuron)
        off.d.zero_()
        for offset in range(0, len(cache.val_ids), config.batch_size):
            if stop():
                return None
            data, labels = _batch(cache, cache.val_ids[offset:offset + config.batch_size], device)
            rows.append(_batch_stats(model, data, labels, off, windows))
        if stop():
            return None
    raw = _pool(rows)
    correct = raw['closed']['on']['correct']
    if correct / len(cache.val_ids) != state['best_val_accuracy']:
        raise ValueError(f'seed {config.seed}: did not reproduce saved best validation correct count')
    return raw


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _b2_expected(row, seed, checkpoint_sha):
    if row['seed'] != seed or row['checkpoint_sha256'] != checkpoint_sha:
        raise ValueError(f'seed {seed}: B2 record does not bind the same checkpoint')
    raw = row['raw']
    return {'best_epoch': row['best_epoch'], 'on_correct': raw['closed']['correct_on'],
            'd0_correct': raw['closed']['correct_off'], 'samples': raw['closed']['samples'],
            'd0_fixed_transition': [rec['spikes_on_to_step_off'] for rec in raw['branches']]}


def _dynamics_metrics(row):
    n = row['positions']
    if not 0 <= row['spike_changes'] <= n:
        raise ValueError('invalid dynamics counts')
    return {'positions': n, 'spike_changes': row['spike_changes'],
            'spike_change_rate': row['spike_changes'] / n if n else None,
            'mean_abs_pre_reset_shift': row['abs_pre_reset_shift_sum'] / n if n else None,
            'mean_abs_post_reset_shift': row['abs_post_reset_shift_sum'] / n if n else None}


def _readout_metrics(row):
    n = row['samples']
    if not 0 <= row['correct'] <= n or not 0 <= row.get('prediction_changes', 0) <= n:
        raise ValueError('invalid readout counts')
    result = {'samples': n, 'correct': row['correct'], 'accuracy': row['correct'] / n,
              'mean_margin': row['margin_sum'] / n}
    if 'prediction_changes' in row:
        result.update(prediction_changes=row['prediction_changes'], prediction_change_rate=row['prediction_changes'] / n,
                      mean_margin_shift=row['margin_shift_sum'] / n,
                      mean_abs_margin_shift=row['abs_margin_shift_sum'] / n)
    return result


def _fixed_metrics(row):
    n, table = row['positions'], row['transition']
    if (len(table) != 3 or any(len(line) != 3 for line in table)
            or any(type(x) is not int or x < 0 for line in table for x in line)
            or sum(map(sum, table)) != n):
        raise ValueError('invalid fixed-state transition counts')
    changes = n - sum(table[i][i] for i in range(3))
    return {'positions': n, 'transition': table, 'spike_changes': changes,
            'spike_change_rate': changes / n if n else None,
            **{key.removesuffix('_sum') + '_mean': val / n if n else None
               for key, val in row.items() if key.endswith('_sum')}}


def _metrics(raw, plan, samples):
    size = samples * plan['hidden']
    steps = plan['steps']
    on = _readout_metrics(raw['closed']['on'])
    if on['samples'] != samples:
        raise ValueError('incorrect validation denominator')
    closed = {'on': on}
    for name in ('mid', 'd0', 'mid_to_d0'):
        row = raw['closed'][name]
        readout, dynamics = _readout_metrics(row['readout']), _dynamics_metrics(row['dynamics'])
        if readout['samples'] != samples or dynamics['positions'] != size * steps:
            raise ValueError('incorrect closed-loop denominator')
        closed[name] = {'readout': readout, 'dynamics': dynamics}
    fixed = {}
    for name in ('mid', 'd0'):
        branches = raw['fixed'][name]
        if len(branches) != len(SIGN_ORDER) or any(len(b) != len(THRESHOLD_EDGES) + 1 for b in branches):
            raise ValueError('incorrect fixed-state layout')
        branch = [_fixed_metrics(_pool(b)) for b in branches]
        threshold = [_fixed_metrics(_pool(list(b))) for b in zip(*branches, strict=True)]
        total = _fixed_metrics(_pool([entry for b in branches for entry in b]))
        if (total['positions'] != size * steps or branch[1]['spike_changes'] != 0
                or (branch[1]['positions'] and branch[1]['abs_realized_delta_mean'] != 0)):
            raise ValueError('incorrect fixed-state denominator or silence changed')
        fixed[name] = {'total': total, 'by_branch': branch, 'by_threshold_distance': threshold,
                       'by_branch_and_threshold_distance': [[_fixed_metrics(x) for x in b] for b in branches]}
    windows = []
    for (start, end), row in zip(plan['windows'], raw['windows'], strict=True):
        results = {'window': [start, end]}
        for name in ('closed_readout', 'fixed_readout'):
            results[name] = _readout_metrics(row[name])
            if row[name]['samples'] != samples:
                raise ValueError('incorrect window readout denominator')
        for name, n in (('closed_inside', end - start), ('fixed_inside', end - start),
                        ('closed_after', steps - end)):
            results[name] = _dynamics_metrics(row[name])
            if row[name]['positions'] != size * n:
                raise ValueError('incorrect window dynamics denominator')
        observed_steps = min(plan['post_steps'], steps - end)
        if len(row['after_by_step']) != observed_steps or any(x['positions'] != size for x in row['after_by_step']):
            raise ValueError('incorrect window follow-up denominator')
        results['after_by_step'] = [{'time': end + i, 'steps_after_restoration': i + 1, **_dynamics_metrics(x)}
                                    for i, x in enumerate(row['after_by_step'])]
        for name in ('factual_exposure_inside', 'closed_exposure_inside'):
            exposure = row[name]
            n = results['closed_inside']['positions']
            if sum(x['fired'] for x in exposure.values()) > n or any(
                    not 0 <= x['nonzero_residual'] <= x['fired'] for x in exposure.values()):
                raise ValueError('incorrect firing exposure counts')
            results[name] = {sign: {**x, 'firing_rate': x['fired'] / n} for sign, x in exposure.items()}
        logit = row['logit_decomposition']
        n = logit['entries']
        if n != samples * plan['classes']:
            raise ValueError('incorrect logit decomposition denominator')
        results['logit_decomposition'] = {k: {'mean': logit[k]['sum'] / n,
                                             'mean_abs': logit[k]['abs_sum'] / n}
                                         for k in ('inside', 'after', 'actual')}
        results['logit_decomposition']['max_abs_reconstruction_error'] = logit['max_abs_reconstruction_error']
        windows.append(results)
    return {'fixed': fixed, 'closed': closed, 'windows': windows}


def _check_seed(row, plan, plan_sha, seed):
    key = str(seed)
    if (row['schema'] != SCHEMA or row['seed'] != seed or row['freeze_sha256'] != plan['freeze_sha256']
            or row['plan_sha256'] != plan_sha or row['checkpoint_sha256'] != plan['checkpoint_sha256_by_seed'][key]
            or row['b2_seed_sha256'] != plan['b2_seed_sha256_by_seed'][key]):
        raise ValueError(f'seed {seed}: incompatible replay result; use a different --out')
    metrics = _metrics(row['raw'], plan, plan['validation_samples'])
    expected = plan['b2_reference_by_seed'][key]
    if (row['best_epoch'] != expected['best_epoch'] or metrics['closed']['on']['samples'] != expected['samples']
            or metrics['closed']['on']['correct'] != expected['on_correct']
            or metrics['closed']['d0']['readout']['correct'] != expected['d0_correct']
            or [x['transition'] for x in metrics['fixed']['d0']['by_branch']] != expected['d0_fixed_transition']):
        raise ValueError(f'seed {seed}: original/d0 correct counts or d0 fixed-state matrices disagree with B2')
    return metrics


def _paired_pp(scores, samples):
    if len(scores) != 10:
        raise ValueError('the frozen paired interval requires ten seeds')
    by_seed = [100 * (left - right) / samples for left, right in scores]
    avg = mean(by_seed)
    half = 2.2621571628540993 * stdev(by_seed) / math.sqrt(len(by_seed))  # t_(0.975, 9)
    return {'by_seed': dict(zip(map(str, _FORMAL_SEEDS), by_seed, strict=True)),
            'mean': avg, 'ci95': [avg - half, avg + half]}


def summarize_replay(out):
    """Recompute all pooled results and paired intervals from seed JSON alone."""
    out = Path(out)
    plan_path = out / 'replay-plan.json'
    plan_sha = _sha256(plan_path)
    plan = _read_json(plan_path)
    if plan['schema'] != SCHEMA or plan['seeds'] != list(_FORMAL_SEEDS):
        raise ValueError('incompatible B3-R replay plan')
    rows, per_seed, hashes = [], [], {}
    for seed in _FORMAL_SEEDS:
        path = out / f'seed{seed}.json'
        if not path.is_file():
            raise ValueError(f'missing replay result for seed {seed}; run all seeds first')
        row = _read_json(path)
        metrics = _check_seed(row, plan, plan_sha, seed)
        rows.append(row['raw'])
        per_seed.append({'seed': seed, 'best_epoch': row['best_epoch'], 'metrics': metrics})
        hashes[str(seed)] = _sha256(path)
    raw = _pool(rows)
    samples = plan['validation_samples']
    counts = [(x['closed']['on']['correct'], x['closed']['mid']['readout']['correct'],
               x['closed']['d0']['readout']['correct']) for x in rows]
    split = _paired_pp([(on, mid) for on, mid, _ in counts], samples)
    common = _paired_pp([(mid, d0) for _, mid, d0 in counts], samples)
    return {'schema': SCHEMA, 'freeze_sha256': plan['freeze_sha256'], 'plan_sha256': plan_sha,
            'axes': {key: plan[key] for key in ('sign_order', 'threshold_distance_edges', 'windows', 'post_steps')},
            'seed_sha256': hashes, 'raw': raw, 'metrics': _metrics(raw, plan, samples * len(rows)),
            'per_seed': per_seed, 'delta_split_pp': split, 'delta_common_pp': common,
            'supports_split_dependence': split['mean'] >= 0.5 and split['ci95'][0] > 0}


def _nonoverlap(out, *paths):
    if any(out == p or out in p.parents or p in out.parents for p in paths):
        raise ValueError('use a separate, nonoverlapping replay output directory')


def _verified_run(args, stop, out, b1, b2, freeze_sha, frozen):
    import torch
    from .shd_data import load_cache
    from .shd_train import RunConfig, _device, _load

    meta = _read_json(b1 / 'training-data.json')
    formal_path = b1 / 'formal-plan.json'
    formal = [RunConfig(**row) for row in _read_json(formal_path)]
    complete = _read_json(b1 / 'formal-complete.json')
    pairs = {(cfg.seed, cfg.variant) for cfg in formal}
    if (pairs != {(seed, kind) for seed in _FORMAL_SEEDS for kind in _VARIANTS}
            or len(formal) != len(pairs) or complete['runs'] != len(formal)
            or complete['selected_gain'] != 4
            or any(cfg != RunConfig(cfg.variant, cfg.seed, 4) for cfg in formal)):
        raise ValueError('B1 does not contain the completed formal 60-epoch, gain-4 plan')
    configs = sorted((cfg for cfg in formal if cfg.variant == 'polarity'), key=lambda c: c.seed)
    paths = {str(cfg.seed): _run_dir(b1, 'formal', cfg) / 'latest.pt' for cfg in configs}
    checkpoint_sha = {seed: _sha256(p) for seed, p in paths.items()}
    formal_sha = _sha256(formal_path)
    b2_plan_path = b2 / 'replay-plan.json'
    b2_plan = _read_json(b2_plan_path)
    if (b2_plan['b1_plan_sha256'] != formal_sha or b2_plan['train_fingerprint'] != meta['train_fingerprint']
            or b2_plan['device'] != meta['device'] or b2_plan['sign_order'] != list(SIGN_ORDER)
            or b2_plan['checkpoint_sha256_by_seed'] != checkpoint_sha):
        raise ValueError('B2 replay plan does not bind the same B1 inputs and checkpoint set')
    b2_paths = {seed: b2 / f'seed{seed}.json' for seed in paths}
    b2_sha = {seed: _sha256(p) for seed, p in b2_paths.items()}
    expected = {seed: _b2_expected(_read_json(p), int(seed), checkpoint_sha[seed]) for seed, p in b2_paths.items()}
    if args.device.split(':', 1)[0] != meta['device'].split(':', 1)[0]:
        raise ValueError('use the original B1 device')
    device = _device(args.device)
    if str(device) != meta['device']:
        raise ValueError('use the original B1 device')
    device_name = torch.cuda.get_device_name(device) if device.type == 'cuda' else None
    runtime = {'torch': str(torch.__version__), 'python': platform.python_version(),
               'cuda_build': torch.version.cuda}
    if device.type == 'cuda':
        runtime['cuda_device'] = device_name
    if any(frozen['environment'][key] != val for key, val in runtime.items()):
        raise ValueError('replay runtime does not match the frozen Python, PyTorch and device environment')
    cache = load_cache(args.cache)
    if (cache.kind != 'train' or cache.fingerprint != meta['train_fingerprint']
            or (len(cache.val_ids), cache.steps, cache.channels) != (1225, 140, 700)):
        raise ValueError('use the original B1 train cache with 1,225 validation samples; no test cache is accepted')
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    plan = {'schema': SCHEMA, 'freeze_sha256': freeze_sha, 'device': str(device),
            'device_name': device_name or 'CPU', 'torch_version': runtime['torch'],
            'python_version': runtime['python'], 'cuda_version': runtime['cuda_build'], 'precision': 'deterministic FP32',
            'seeds': list(_FORMAL_SEEDS), 'sign_order': list(SIGN_ORDER), 'windows': [list(w) for w in WINDOWS],
            'post_steps': POST_STEPS, 'threshold_distance_edges': list(THRESHOLD_EDGES), 'steps': cache.steps,
            'validation_samples': len(cache.val_ids), 'hidden': configs[0].hidden, 'classes': configs[0].classes,
            'train_fingerprint': cache.fingerprint, 'b1_plan_sha256': formal_sha,
            'checkpoint_sha256_by_seed': checkpoint_sha, 'b2_plan_sha256': _sha256(b2_plan_path),
            'b2_seed_sha256_by_seed': b2_sha, 'b2_reference_by_seed': expected}
    def evaluate_seed(cfg):
        path = paths[str(cfg.seed)]
        state = _load(path, cfg)
        if (state['status'] != 'complete' or state['epoch'] != cfg.epochs or state['device'] != str(device)
                or state['dataset_fingerprint'] != cache.fingerprint):
            raise ValueError(f'incompatible completed checkpoint: {path}')
        return state['best_epoch'], _evaluate(state, cfg, cache, device, stop)

    return _run_seeds(out, plan, configs, paths, b2_paths, evaluate_seed, stop, selected=args.seed)


def _run_seeds(out, plan, configs, paths, b2_paths, evaluate_seed, stop, *, selected=None):
    plan_path = out / 'replay-plan.json'
    _bind(plan_path, plan)
    plan_sha = _sha256(plan_path)
    for cfg in configs:
        if selected is not None and cfg.seed != selected:
            continue
        if stop():
            return False
        key = str(cfg.seed)
        path = out / f'seed{cfg.seed}.json'
        if path.exists():
            _check_seed(_read_json(path), plan, plan_sha, cfg.seed)
            continue
        t0 = perf_counter()
        best_epoch, raw = evaluate_seed(cfg)
        if raw is None:
            return False
        checkpoint_sha = plan['checkpoint_sha256_by_seed'][key]
        b2_sha = plan['b2_seed_sha256_by_seed'][key]
        row = {'schema': SCHEMA, 'seed': cfg.seed, 'best_epoch': best_epoch, 'freeze_sha256': plan['freeze_sha256'],
               'plan_sha256': plan_sha, 'checkpoint_sha256': checkpoint_sha, 'b2_seed_sha256': b2_sha, 'raw': raw}
        metrics = _check_seed(row, plan, plan_sha, cfg.seed)
        if _sha256(paths[key]) != checkpoint_sha or _sha256(b2_paths[key]) != b2_sha:
            raise ValueError(f'seed {cfg.seed}: B1 checkpoint or B2 record changed during replay')
        _bind(path, row)
        m = metrics['closed']
        print(f'Seed {cfg.seed} accepted in {perf_counter() - t0:.2f} s: '
              f'on={m["on"]["correct"]}, mid={m["mid"]["readout"]["correct"]}, '
              f'd0={m["d0"]["readout"]["correct"]} / {m["on"]["samples"]}.', flush=True)
    return True


def _run(args, stop):
    from .shd_b3_freeze import verify_freeze

    # Set cuBLAS determinism before importing the SHD/PyTorch modules.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    out, b1, b2 = args.out.resolve(), args.b1.resolve(), args.b2_replay.resolve()
    cache, freeze = args.cache.resolve(), args.freeze.resolve()
    _nonoverlap(out, b1, b2, cache, freeze)

    def verify():
        if _sha256(freeze) != freeze_sha:
            raise ValueError('freeze manifest changed during replay')
        stamp = verify_freeze(freeze, stage='replay', cache=cache, b1=b1, b2_replay=b2)
        if _sha256(freeze) != freeze_sha:
            raise ValueError('freeze manifest changed while validating replay inputs')
        return stamp

    with _output_lock(out):
        freeze_sha = _sha256(freeze)
        frozen = verify()
        try:
            done = _verified_run(args, stop, out, b1, b2, freeze_sha, frozen)
        finally:
            verify()
        if done and args.seed is None:
            _bind(out / 'replay-summary.json', summarize_replay(out))
        return done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--seed', type=int, choices=_FORMAL_SEEDS, help='run only this seed for staged acceptance')
    selection.add_argument('--summarize', action='store_true', help='recompute from JSON only, without SHD or torch')
    parser.add_argument('--cache', type=Path, help='frozen B1 training cache; required unless --summarize')
    parser.add_argument('--freeze', type=Path, default=Path('results/shd-b3/freeze.json'))
    parser.add_argument('--b1', type=Path, default=Path('results/shd'))
    parser.add_argument('--b2-replay', type=Path, default=Path('results/shd-replay'))
    parser.add_argument('--out', type=Path, default=Path('results/shd-b3/replay'))
    parser.add_argument('--device', default='cuda', help='original B1 device (e.g. cuda or cuda:0)')
    parser.add_argument('--max-minutes', type=_positive_float, help='pause after this session time limit')
    parser.add_argument('--reserve-percent', type=_reserve, default=15, help='pause on battery at this level')
    args = parser.parse_args(argv)
    if args.cache is None and not args.summarize:
        parser.error('--cache is required for replay')
    try:
        if args.summarize:
            _nonoverlap(args.out.resolve(), args.b1.resolve(), args.b2_replay.resolve(), args.freeze.resolve(),
                        *([args.cache.resolve()] if args.cache is not None else []))
            with _output_lock(args.out):
                _bind(args.out / 'replay-summary.json', summarize_replay(args.out))
            print('Recomputed B3-R summary from ten atomic seed records.', flush=True)
            return 0
        stop = StopController(args.max_minutes, args.reserve_percent)
        with stop.signals():
            complete = not stop() and _run(args, stop)
        if not complete:
            print(f'Paused: {stop.reason or "stop requested"}. Repeat to resume.', flush=True)
        elif args.seed is None:
            print('B3-R complete; no official test data was read.', flush=True)
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, TypeError, IndexError) as exc:
        parser.exit(1, f'SHD B3-R: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
