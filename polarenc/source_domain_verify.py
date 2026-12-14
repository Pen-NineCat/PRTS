"""Read-only PE8X completion verification; no training, inference or target access.

Only the original approval, the frozen repository files and the completed run's
metadata/checkpoints are read. The pinned prepared manifest is already embedded
in the plan; neither its encoded cache nor any corpus is needed. Model forwards
are not replayed: this verifies the stored internal replay evidence, not logits.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path
import pickle
import re


_ROOT = Path(__file__).resolve().parents[2]
_REVISION = 'pe8-sst2-dev-exploration-v1'
_STAGE = 'pe8-source-domain-formal'
_PREPARED = 'e66927709dba177b558c8a5dfa6f6a137e27c639cabf9b3885c218c234325a25'
# Canonical digest of the gate's historical-target descriptor; intentionally opaque.
_TARGET_COMMITMENT = '1f986ca232314f14fb9bccbeb99f450cfb30f7d219cb9ae74b9a928408092dc0'
_DESIGN = 'PolarEncoder/Docs/Plans/PE8X_Amazon主训练与SST2跨域对照.md'
_FORMAL_DESIGN = 'PolarEncoder/Docs/Plans/PE8F_完整训练冻结方案.md'
_ARM = {'MB': 'magnitude', 'SB': 'signed'}
_DOMAINS = ('sst2', 'amazon')
_SEEDS = tuple(range(10))
_SITES = ('embed', 'deep')
_STATES = ('best', 'final')
_COUNTS = ('pos', 'neg', 'event', 'near_pos', 'near_neg')
_WINDOWS = {'embed': 'embed.quantizer.window', 'deep': 'deep.window'}
_SIZES = {'train': 40000, 'valid': 4000, 'calibration': 768}
_BUDGET = 18000
_EPOCHS, _BATCH, _SLOTS, _WIDTH, _MAX_LEN, _HEADS, _FF_WIDTH = 6, 64, 4, 128, 64, 4, 256
_VOCAB_SIZE = 16384
_LR = 3e-4


def _sources(*modules):
    return tuple(f'PolarEncoder/polarenc/{name}.py' for name in modules)


_BASE = ('.python-version', 'pyproject.toml', 'uv.lock', *_sources('__init__', 'model', 'data', 'runner', 'audit', 'pilot'))
_FORMAL_FILES = (*_BASE, _FORMAL_DESIGN, *_sources(
    'source_domain_formal_data', 'source_domain_prepare', 'source_domain_formal', 'source_domain_gate',
    'source_domain_analysis', 'adaptive_formal_gate', 'adaptive_probe_analysis'))
_PREPARED_FILES = (*_BASE, _FORMAL_DESIGN, 'PolarEncoder/Docs/Plans/PE0-2_嵌入极性实验方案.md', *_sources(
    'source_domain_prepare', 'source_domain_formal_data', 'source_domain_data', 'new_domain_panel', 'yelp_panel'))
_APPROVAL_FILES = (_DESIGN, *_sources('source_domain_sst2_gate', 'source_domain_analysis'))
_SHA256 = re.compile(r'[0-9a-f]{64}')


class VerificationError(ValueError):
    """The supplied artifacts do not establish completed PE8X integrity."""


def _require(condition, reason):
    if not condition:
        raise VerificationError(reason)


def _keys(obj, expected, label):
    _require(isinstance(obj, Mapping) and obj.keys() == set(expected), f'{label}: unexpected fields')


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _digest(obj):
    return sha256(_canonical(obj)).hexdigest()


def _same(actual, expected, label):
    _require(_canonical(actual) == _canonical(expected), f'{label}: mismatch')


def _hex(value):
    return type(value) is str and _SHA256.fullmatch(value) is not None


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _number(value, low=0, high=math.inf):
    return type(value) in (int, float) and low <= value <= high and math.isfinite(value)


def _ordinary(path, *, directory=False):
    check = path.is_dir if directory else path.is_file
    _require(not path.is_symlink() and check() and path.resolve(strict=True) == path,
             f'{path.name}: missing or redirected {"directory" if directory else "file"}')
    return path


def _json(path):
    def object_hook(pairs):
        out = dict(pairs)
        _require(len(out) == len(pairs), f'{path.name}: duplicate JSON key')
        return out

    def invalid_constant(_):
        raise VerificationError(f'{path.name}: nonfinite JSON value')

    return json.loads(_ordinary(path).read_text(encoding='utf-8'), object_pairs_hook=object_hook,
                      parse_constant=invalid_constant)


def _file_hash(handle):
    digest = sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def _source_pins():
    # Hash only independently enumerated repository paths, never names supplied by artifacts.
    result = {}
    for name in dict.fromkeys((*_FORMAL_FILES, *_PREPARED_FILES, *_APPROVAL_FILES)):
        with _ordinary(_ROOT / name).open('rb') as handle:
            result[name] = _file_hash(handle)
    return result


def _subset(pins, names):
    return {name: pins[name] for name in names}


def _authorization(approval, pins, expected_approval_sha256):
    binding = dict(kind='pe8x-exploratory-training-approval-v1', revision=_REVISION,
                   scope='exploratory-training-only-no-evaluation', prepared_digest=_PREPARED,
                   historical_target_digest=_TARGET_COMMITMENT, protocol_sha256=pins[_DESIGN],
                   implementation_digest=_digest(_subset(pins, _APPROVAL_FILES)), max_active_seconds=_BUDGET)
    _keys(approval, (*binding, 'authority_ref'), 'PE8X approval')
    _same(_subset(approval, binding), binding, 'PE8X approval binding')
    _require(type(approval['authority_ref']) is str and bool(approval['authority_ref'].strip()),
             'PE8X approval authority reference is empty')
    digest = _digest(approval)
    _require(expected_approval_sha256 is None or (_hex(expected_approval_sha256) and digest == expected_approval_sha256),
             'PE8X approval does not match the independently supplied SHA-256')
    return dict(revision=_REVISION, prepared_digest=_PREPARED, max_active_seconds=_BUDGET,
                panel_commitment_sha256=_TARGET_COMMITMENT, holdout_protocol_sha256=pins[_DESIGN],
                approval_sha256=digest)


def _settings():
    batches = _SIZES['train'] // _BATCH
    return dict(sizes=_SIZES, epochs=_EPOCHS, batch_size=_BATCH, batches_per_epoch=batches,
                steps_per_cell=_EPOCHS * batches, regularizer=.20, rate_target=.20,
                adamw=dict(lr=_LR, betas=[.9, .999], eps=1e-8, decay=.01, foreach=False, fused=False),
                gradient_clip=1., precision='fp32',
                calibration='original classifier, per domain and arm, before the first update')


def _name(seed, domain, arm):
    return f'seed-{seed:02d}/{domain}/{arm}'


def _cells():
    cells = [(domain, arm) for domain in _DOMAINS for arm in _ARM]
    for seed in _SEEDS:
        shift = seed % len(cells)
        for domain, arm in cells[shift:] + cells[:shift]:
            yield seed, domain, arm


def _cell_spec(seed, arm):
    return dict(seed=seed, regularizer=.20, embed=_ARM[arm], deep='binary', epochs=_EPOCHS, batch_size=_BATCH,
                steps=_SLOTS, width=_WIDTH, max_len=_MAX_LEN, heads=_HEADS, ff_width=_FF_WIDTH)


def _check_plan(plan, auth, pins):
    frozen = dict(version=1, stage=_STAGE, authorization=auth, prepared_digest=_PREPARED,
                  files=_subset(pins, _FORMAL_FILES), cells={_name(s, d, a): _cell_spec(s, a) for s, d, a in _cells()},
                  order=[_name(*row) for row in _cells()], settings=_settings(),
                  train_order='CPU randperm(seed * 1000003 + zero-based epoch), hashed positional indices',
                  selection='Maximum internal valid correct; ties earliest; replay best and final',
                  rate_rules=dict(range=[.17, .23], max_arm_gap=.03, min_tail=.005,
                                  negative_fraction=[.10, .90], screen_within_domain_only=True),
                  selected_accuracy_min=.55,
                  external_evaluation='not accessible; authorization contains only opaque commitment digests')
    _keys(plan, (*frozen, 'prepared', 'environment', 'matching'), 'plan')
    for field, value in frozen.items():
        _same(plan[field], value, f'plan {field}')
    prepared = plan['prepared']
    _require(_digest(prepared) == _PREPARED, 'embedded prepared manifest digest mismatch')
    _same(prepared['files'], _subset(pins, _PREPARED_FILES), 'prepared source pins')
    _require(prepared['stage'] == 'pe8-formal-inputs' and prepared['version'] == 1
             and prepared['vocab_size'] == _VOCAB_SIZE and _hex(prepared['encoded_cache_sha256']),
             'wrong prepared manifest identity')
    _keys(prepared['training_splits'], _DOMAINS, 'prepared domains')
    tokens = {}
    for domain in _DOMAINS:
        splits = prepared['training_splits'][domain]['splits']
        _keys(splits, _SIZES, 'prepared split names')
        tokens[domain] = {}
        for split, n in _SIZES.items():
            row = splits[split]
            _same(row['rows'], n, f'{domain} {split} rows')
            _same(row['label_counts'], {'0': n // 2, '1': n // 2}, f'{domain} {split} balance')
            count = row['valid_tokens']
            _require(_integer(count, n, n * _MAX_LEN), f'{domain} {split} valid token count')
            tokens[domain][split] = count
    env = plan['environment']
    fixed_env = dict(device='cuda:0', threads=1, precision='fp32', deterministic=True,
                     tf32_matmul=False, tf32_cudnn=False, cublas_workspace=':4096:8')
    _same(_subset(env, fixed_env), fixed_env, 'plan deterministic CUDA environment')
    return tokens


def _check_summary(summary, plan_digest, order, clock):
    expected = dict(status='internal_training_complete', plan_digest=plan_digest,
                    max_active_seconds=_BUDGET, total_cells=len(order), complete_cells=len(order),
                    external_evaluation_performed=False)
    _keys(summary, (*expected, 'active_seconds', 'checkpoint_sha256', 'audit_digest', 'pair_audits',
                    'selected_rate_exposure_passes', 'selected_accuracy_readable'), 'summary')
    for field, value in expected.items():
        _same(summary[field], value, f'summary {field}')
    _keys(clock, ('active_seconds',), 'clock ledger')
    active = summary['active_seconds']
    _require(_number(active, 0, _BUDGET) and active < _BUDGET and _number(clock['active_seconds'], active, 2**53),
             'inconsistent completion time or rolled-back active-time ledger')
    for field in ('checkpoint_sha256', 'audit_digest'):
        _keys(summary[field], order, f'summary {field} matrix')
        _require(all(map(_hex, summary[field].values())), f'summary {field}: invalid SHA-256')


def _tensor_sha(tensor):
    return sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def _state_digest(state):
    return _digest({name: [list(t.shape), str(t.dtype), _tensor_sha(t)] for name, t in state.items()})


def _reference_models(matching):
    import torch
    from .model import PolarClassifier

    _keys(matching, map(str, _SEEDS), 'matching seed topology')
    for seed in _SEEDS:
        models, hashes, budgets = {}, {}, set()
        for arm, mode in _ARM.items():
            with torch.random.fork_rng(devices=[]), torch.device('cpu'), torch.no_grad():
                torch.random.default_generator.manual_seed(seed)
                model = PolarClassifier(_VOCAB_SIZE, mode, 'binary', steps=_SLOTS, width=_WIDTH,
                                        max_len=_MAX_LEN, heads=_HEADS, ff_width=_FF_WIDTH)
            parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
            _require(all(p.dtype == torch.float32 for p in parameters.values()), 'reference models must be FP32')
            hashes[arm] = _state_digest(parameters)
            budgets.add(sum(p.numel() for p in parameters.values()))
            models[arm] = model
        _require(len(set(hashes.values())) == len(budgets) == 1, 'reference arms differ in initialization or budget')
        params = budgets.pop()
        orders = [_tensor_sha(torch.randperm(_SIZES['train'], dtype=torch.int64, device='cpu',
                                             generator=torch.Generator(device='cpu').manual_seed(seed * 1000003 + e)))
                  for e in range(_EPOCHS)]
        expected = dict(initial_parameter_digests={_name(seed, d, a): hashes[a] for d in _DOMAINS for a in _ARM},
                        params=params, order_sha256=orders)
        _same(matching[str(seed)], expected, f'seed {seed} matching topology, initial parameters and batch order')
        yield seed, models, params


def _read_checkpoint(path, digest):
    import torch

    with _ordinary(path).open('rb') as handle:
        def stamp():
            stat = os.fstat(handle.fileno())
            return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

        before = stamp()
        _require(_file_hash(handle) == digest, 'checkpoint byte SHA-256 mismatch')
        handle.seek(0)
        record = torch.load(handle, map_location='cpu', weights_only=True)
        _require(stamp() == before, 'checkpoint changed during verification')
        return record


def _metrics(row, label):
    n = _SIZES['valid']
    _require(type(row['n']) is int and row['n'] == n and _integer(row['correct'], 0, n) and _number(row['nll']),
             f'{label}: invalid internal validation denominator, correct count or NLL')
    return {k: row[k] for k in ('n', 'correct', 'nll')}


def _history(record, identity, params):
    settings = _settings()
    _same(_subset(record, ('format', 'identity', 'complete', 'epoch', 'next_batch', 'completed_steps', 'params')),
          dict(format=1, identity=identity, complete=True, epoch=_EPOCHS, next_batch=0,
               completed_steps=settings['steps_per_cell'], params=params), 'complete checkpoint identity or update budget')
    _same(record['accumulator'], dict(samples=0, steps=0, total_loss=0., ce_loss=0., rate_loss=0., grad_norm=0.,
                                     grad_max=0., clipped=0), 'completed checkpoint accumulator')
    history = record['history']
    _require(type(history) is list and len(history) == _EPOCHS, 'checkpoint history epoch count')
    batches = settings['batches_per_epoch']
    for epoch, row in enumerate(history, 1):
        values = ('elapsed_seconds', 'loss', 'ce', 'rate_loss', 'grad_max', 'grad_mean')
        _keys(row, ('epoch', 'train_steps', 'train_samples', 'lr', 'valid', 'clipped_steps', *values), 'epoch history')
        _same(_subset(row, ('epoch', 'train_steps', 'train_samples', 'lr')),
              dict(epoch=epoch, train_steps=batches, train_samples=_SIZES['train'], lr=_LR), 'epoch history update budget')
        _require(_integer(row['clipped_steps'], 0, batches) and all(_number(row[k]) for k in values),
                 'epoch history has invalid training diagnostics')
        _keys(row['valid'], ('n', 'correct', 'nll'), 'epoch history internal validation')
        _metrics(row['valid'], 'epoch history')
    best = record['best']
    _keys(best, ('n', 'correct', 'nll', 'epoch', 'model'), 'best checkpoint')
    picked = max(history, key=lambda row: (row['valid']['correct'], -row['epoch']))
    _same(dict(epoch=best['epoch'], **_metrics(best, 'best checkpoint')),
          dict(epoch=picked['epoch'], **picked['valid']), 'best must use maximum internal correct; ties earliest')
    return best, history[-1]['valid']


def _dense_float(t, shape):
    import numpy as np
    import torch

    return (type(t) is torch.Tensor and t.device.type == 'cpu' and t.dtype == torch.float32
            and t.layout == torch.strided and t.shape == shape and bool(np.isfinite(t.detach().numpy()).all()))


def _optimizer(record, model):
    opt = record['optimizer']
    _keys(opt, ('state', 'param_groups'), 'checkpoint optimizer')
    groups = opt['param_groups']
    ref = model.optimizer_groups()
    _require(type(groups) is list and len(groups) == len(ref), 'checkpoint optimizer group topology')
    index = 0
    for saved, original in zip(groups, ref, strict=True):
        params = original['params']
        ids = list(range(index, index + len(params)))
        fixed = dict(params=ids, lr=_LR, betas=[.9, .999], eps=1e-8, weight_decay=original['weight_decay'],
                     foreach=False, fused=False, amsgrad=False, maximize=False, capturable=False, differentiable=False)
        _same(_subset(saved, fixed), fixed, 'checkpoint AdamW group settings')
        _require(saved.get('decoupled_weight_decay', True) is True, 'checkpoint must use decoupled AdamW decay')
        for param_id, param in zip(ids, params, strict=True):
            moment = opt['state'][param_id]
            _keys(moment, ('step', 'exp_avg', 'exp_avg_sq'), 'checkpoint AdamW moments')
            step = moment['step']
            _require(_dense_float(step, ()) and step.item() == _settings()['steps_per_cell'], 'checkpoint AdamW update count')
            _require(all(_dense_float(moment[k], param.shape) for k in ('exp_avg', 'exp_avg_sq')),
                     'checkpoint AdamW moment topology or values')
        index += len(params)
    _require(opt['state'].keys() == set(range(index)) and all(type(k) is int for k in opt['state']),
             'checkpoint AdamW parameter IDs')


def _positive_vector(vector, label):
    _require(type(vector) is list and len(vector) == _SLOTS and all(_number(v) and v > 0 for v in vector),
             f'{label}: invalid threshold or proxy window')


def _calibration(rows, tokens, arm):
    _keys(rows, _SITES, 'calibration sites')
    denominator = tokens * _WIDTH
    counts = ('pos', 'neg', 'event', 'tie_pos', 'tie_neg')
    for site, row in rows.items():
        _keys(row, (*counts, 'rate', 'theta', 'window', 'denominator'), 'calibration')
        _same(row['denominator'], denominator, f'{site} calibration denominator')
        for field in ('theta', 'window'):
            _positive_vector(row[field], f'{site} calibration {field}')
        _require(all(type(row[k]) is list and len(row[k]) == _SLOTS for k in (*counts, 'rate')),
                 'calibration slot topology')
        for pos, neg, event, tp, tn, rate in zip(*(row[k] for k in (*counts, 'rate')), strict=True):
            _require(all(_integer(v, 0, denominator) for v in (pos, neg, event, tp, tn))
                     and pos + neg == event and event + tp + tn <= denominator
                     and (site != 'deep' or neg == tn == 0)
                     and _number(rate, 0, 1) and math.isclose(rate, event / denominator, rel_tol=0., abs_tol=1e-15),
                     f'{arm}/{site} calibration counts or rate')


def _weights(state, original, audit, label):
    import numpy as np
    import torch.nn.functional as F

    _keys(state, original, f'{label} model topology')
    _require(all(_dense_float(t, original[k].shape) for k, t in state.items()), f'{label} invalid checkpoint weights')
    _require(not state['token_embedding.weight'][0].detach().numpy().any(), f'{label} PAD embedding changed')
    for k in ('token_embedding.weight', 'head.weight'):
        _require(not np.array_equal(state[k].detach().numpy(), original[k].numpy()), f'{label} {k} never updated')
    _same(audit[label]['model_sha256'], _state_digest(state), f'{label} model state SHA-256')
    for site, key in _WINDOWS.items():
        _same(state[key].tolist(), audit['calibration'][site]['window'], f'{label} {site} frozen checkpoint window')
        rho = state[key.removesuffix('.window') + '.rho'].detach()
        theta = (F.softplus(rho) + 1e-3).tolist()
        _require(all(math.isclose(a, b, rel_tol=2e-6, abs_tol=1e-8)
                     for a, b in zip(theta, audit[label]['sites'][site]['theta'], strict=True)),
                 f'{label} {site} audit thresholds do not match checkpoint')


def _entropy(counts, total):
    return -sum((v / total) * math.log2(v / total) for v in counts if v) if total else 0.


def _close(actual, expected):
    return _number(actual) and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)


def _site(details, mode, tokens, window):
    import numpy as np

    denominator = tokens * _WIDTH
    _keys(details, ('steps', 'pairs', 'valid_tokens', 'width', 'channel_counts', 'theta', 'window', 'mode'), 'audit site')
    _same(_subset(details, ('mode', 'valid_tokens', 'width', 'window')),
          dict(mode=mode, valid_tokens=tokens, width=_WIDTH, window=window), 'audit site mode, denominator or window')
    _positive_vector(details['theta'], 'audit theta')
    channels, steps = details['channel_counts'], details['steps']
    _keys(channels, _COUNTS, 'audit channel counts')
    _require(type(steps) is list and len(steps) == _SLOTS, 'audit slot count')
    for rows in channels.values():
        _require(type(rows) is list and len(rows) == _SLOTS and all(
            type(row) is list and len(row) == _WIDTH and all(_integer(v, 0, tokens) for v in row) for row in rows),
                 'audit channel topology or counts')
    for slot, row in enumerate(steps):
        _keys(row, (*_COUNTS, 'zeros', 'denominator', 'rate', 'negative_fraction', 'symbol_counts', 'entropy_bits',
                    'positive_channels', 'negative_channels', 'channel_rate_quantiles'), 'audit slot')
        counts = {key: channels[key][slot] for key in _COUNTS}
        _require(all(p + n == e for p, n, e in zip(counts['pos'], counts['neg'], counts['event'], strict=True)),
                 'audit per-channel tails do not sum to events')
        totals = {key: sum(nums) for key, nums in counts.items()}
        pos, neg, event = (totals[k] for k in ('pos', 'neg', 'event'))
        _require(mode != 'binary' or neg == totals['near_neg'] == 0, 'binary audit has negative tails')
        symbols = [neg, denominator - event, pos] if mode == 'signed' else [0, denominator - event, event]
        expected = dict(totals, zeros=denominator - event, denominator=denominator, rate=event / denominator,
                        negative_fraction=neg / event if event else None, symbol_counts=symbols,
                        positive_channels=sum(v > 0 for v in counts['pos']), negative_channels=sum(v > 0 for v in counts['neg']))
        _same(_subset(row, expected), expected, 'audit slot denominator, rates and counts')
        _require(_close(row['entropy_bits'], _entropy(symbols, denominator)), 'audit slot entropy')
        quantiles = row['channel_rate_quantiles']
        _keys(quantiles, ('pos', 'neg', 'event'), 'audit channel rate quantiles')
        for key, values in quantiles.items():
            expected_q = np.quantile(np.asarray(counts[key]) / tokens, [0., .1, .5, .9, 1.]).tolist()
            _require(type(values) is list and len(values) == len(expected_q)
                     and all(_close(v, e) for v, e in zip(values, expected_q, strict=True)), 'audit channel rate quantiles')
    pairs = details['pairs']
    _require(type(pairs) is list and len(pairs) == math.comb(_SLOTS, 2), 'audit slot-pair topology')
    for pair, (i, j) in zip(pairs, combinations(range(_SLOTS), 2), strict=True):
        _keys(pair, ('time_pair', 'counts', 'n', 'joint_entropy_bits', 'mutual_info_bits', 'repeated_fraction'), 'audit pair')
        _same(_subset(pair, ('time_pair', 'n')), dict(time_pair=[i, j], n=denominator), 'audit pair denominator or slots')
        table = pair['counts']
        _require(type(table) is list and len(table) == 3 and all(type(row) is list and len(row) == 3
                 and all(_integer(v, 0, denominator) for v in row) for row in table), 'audit joint count table')
        _require(list(map(sum, table)) == steps[i]['symbol_counts']
                 and list(map(sum, zip(*table))) == steps[j]['symbol_counts'], 'audit joint count marginals')
        joint = _entropy([v for row in table for v in row], denominator)
        info = max(0., steps[i]['entropy_bits'] + steps[j]['entropy_bits'] - joint)
        _require(_close(pair['joint_entropy_bits'], joint) and _close(pair['mutual_info_bits'], info)
                 and _close(pair['repeated_fraction'], sum(table[k][k] for k in range(3)) / denominator),
                 'audit joint rates and entropy')


def _gates(seed_audits):
    out = {}
    for label in _STATES:
        within = {}
        for d in _DOMAINS:
            issues = []
            for site in _SITES:
                for slot in range(_SLOTS):
                    rates = []
                    for arm in _ARM:
                        row = seed_audits[d][arm][label]['sites'][site]['steps'][slot]
                        n, event, p, m = (row[k] for k in ('denominator', 'event', 'pos', 'neg'))
                        rate = Fraction(event, n)
                        rates.append(rate)
                        if not Fraction(17, 100) <= rate <= Fraction(23, 100):
                            issues.append(f'{arm}/{site}[{slot}] activity={float(rate):.4f} outside [0.17,0.23]')
                        if site == 'embed' and (min(p, m) * 200 < n or not event or not event <= 10 * m <= 9 * event):
                            issues.append(f'{arm}/{site}[{slot}] dual-tail exposure insufficient (pos={p}, neg={m}, n={n})')
                    gap = max(rates) - min(rates)
                    if gap > Fraction(3, 100):
                        issues.append(f'{site}[{slot}] max activity gap={float(gap):.4f} > 0.03')
            within[d] = dict(passes=not issues, issues=issues)
        ranges = {site: {} for site in _SITES}
        for site in _SITES:
            for a in _ARM:
                slots = []
                for t in range(_SLOTS):
                    by_domain = {d: _subset(seed_audits[d][a][label]['sites'][site]['steps'][t],
                                            ('rate', 'event', 'denominator')) for d in _DOMAINS}
                    rates = [row['rate'] for row in by_domain.values()]
                    slots.append(dict(min_rate=min(rates), max_rate=max(rates), by_domain=by_domain))
                ranges[site][a] = slots
        out[label] = dict(passes=all(row['passes'] for row in within.values()),
                          within_domain=within, cross_domain_ranges=ranges)
    selected = {d: {a: _subset(seed_audits[d][a]['best'], ('correct', 'n')) for a in _ARM} for d in _DOMAINS}
    for arms in selected.values():
        for row in arms.values():
            row['passes'] = 20 * row['correct'] >= 11 * row['n']
    out['selected_accuracy'] = selected
    return out


def _verify_cell(directory, name, arm, model, params, tokens, plan_digest, summary):
    cell = directory / name
    identity = _digest(dict(plan=plan_digest, cell=name))
    saved = _json(cell / 'audit.json')
    _keys(saved, ('identity', 'checkpoint_sha256', 'audit_digest', 'audit'), 'audit envelope')
    checkpoint_sha = summary['checkpoint_sha256'][name]
    audit = saved['audit']
    _same(_subset(saved, ('identity', 'checkpoint_sha256', 'audit_digest')),
          dict(identity=identity, checkpoint_sha256=checkpoint_sha, audit_digest=_digest(audit)), 'audit identity or hash')
    _same(saved['audit_digest'], summary['audit_digest'][name], 'summary audit SHA-256')
    record = _read_checkpoint(cell / 'resume.pt', checkpoint_sha)
    best, final = _history(record, identity, params)
    _optimizer(record, model)
    _keys(audit, ('completed_steps', 'params', 'calibration', 'history', *_STATES), 'cell audit')
    for k in ('completed_steps', 'params', 'calibration', 'history'):
        _same(audit[k], record[k], f'audit/checkpoint {k}')
    _calibration(audit['calibration'], tokens['calibration'], arm)
    original = model.state_dict()
    for label, ref, epoch, state in (('best', best, best['epoch'], best['model']), ('final', final, _EPOCHS, record['model'])):
        row = audit[label]
        _keys(row, ('n', 'correct', 'nll', 'sites', 'params', 'epoch', 'model_sha256'), 'selected state audit')
        _same(_subset(row, ('epoch', 'params')), dict(epoch=epoch, params=params), f'{label} audit epoch or topology')
        metrics = _metrics(row, f'{label} audit')
        _require(metrics['correct'] == ref['correct'] and abs(metrics['nll'] - ref['nll']) <= 1e-9,
                 f'{label} internal replay evidence disagrees with checkpoint history')
        _keys(row['sites'], _SITES, f'{label} audit sites')
        for site, mode in (('embed', _ARM[arm]), ('deep', 'binary')):
            _site(row['sites'][site], mode, tokens['valid'], audit['calibration'][site]['window'])
        _weights(state, original, audit, label)
    if best['epoch'] == _EPOCHS:
        _same(audit['best']['model_sha256'], audit['final']['model_sha256'], 'epoch-six best and final model SHA-256')
    return {label: audit[label] for label in _STATES}


def _completed_directory(directory):
    marker = directory / 'active-session.json'
    _require(not marker.exists() and not marker.is_symlink(), 'active/unclean training session; verify only after clean exit')


def _verify(directory, approval_path, approval_sha):
    _completed_directory(directory)
    _require(not (approval_path.is_relative_to(directory) or directory.is_relative_to(approval_path)),
             'supply the original approval separately from the run directory')
    pins = _source_pins()
    auth = _authorization(_json(approval_path), pins, approval_sha)
    _same(_json(directory / 'authorization.json'), auth, 'run authorization')
    plan = _json(directory / 'plan.json')
    tokens = _check_plan(plan, auth, pins)
    summary, clock = (_json(directory / name) for name in ('summary.json', 'clock.json'))
    plan_digest = _digest(plan)
    order = plan['order']
    _check_summary(summary, plan_digest, order, clock)
    pairs, by_seed = {}, {}
    for seed, models, params in _reference_models(plan['matching']):
        rows = {d: {} for d in _DOMAINS}
        for _, domain, arm in (row for row in _cells() if row[0] == seed):
            name = _name(seed, domain, arm)
            try:
                rows[domain][arm] = _verify_cell(directory, name, arm, models[arm], params, tokens[domain],
                                                 plan_digest, summary)
            except (ValueError, OSError, KeyError, TypeError, RuntimeError, AttributeError, OverflowError,
                    EOFError, pickle.UnpicklingError) as exc:
                raise VerificationError(f'{name}: {exc}') from exc
        pairs[str(seed)] = _gates(rows)
        by_seed[str(seed)] = {d: {a: {label: _subset(rows[d][a][label], ('epoch', 'correct', 'n'))
                                    for label in _STATES} for a in _ARM} for d in _DOMAINS}
    _same(summary['pair_audits'], pairs, 'recomputed per-seed audit gates and cross-domain ranges')
    selected_rate = all(row['best']['passes'] for row in pairs.values())
    selected_accuracy = all(arm['passes'] for row in pairs.values() for arms in row['selected_accuracy'].values()
                            for arm in arms.values())
    _same(summary['selected_rate_exposure_passes'], selected_rate, 'summary selected rate/exposure gate')
    _same(summary['selected_accuracy_readable'], selected_accuracy, 'summary selected accuracy gate')
    _completed_directory(directory)
    _same(_json(directory / 'summary.json'), summary, 'summary changed during verification')
    return dict(status='verified_internal_training_complete', scope='internal-validation-only', revision=_REVISION,
                plan_digest=plan_digest, approval_sha256=auth['approval_sha256'], prepared_digest=_PREPARED,
                verified_cells=len(order), updates_per_cell=_settings()['steps_per_cell'],
                total_updates=len(order) * _settings()['steps_per_cell'], external_evaluation_performed=False,
                selected_rate_exposure_passes=selected_rate, selected_accuracy_readable=selected_accuracy,
                final_rate_exposure_passes=all(row['final']['passes'] for row in pairs.values()),
                by_seed=by_seed,
                gates_by_seed={seed: {label: row[label]['within_domain'] for label in _STATES} |
                               {'selected_accuracy': row['selected_accuracy']} for seed, row in pairs.items()})


def verify_run(directory: str | Path, approval: str | Path, *, expected_approval_sha256: str | None = None) -> dict:
    """Return an internal-only verification summary, or raise ``VerificationError``.

    Pass the original approval from the operator's trusted location, not a copy
    supplied by the run. ``expected_approval_sha256`` is an optional independent
    canonical JSON pin. Run only after the training process has cleanly exited.
    Failed scientific screens are included in the summary, not integrity errors.
    """
    try:
        directory = _ordinary(Path(directory).absolute(), directory=True)
        return _verify(directory, Path(approval).absolute(), expected_approval_sha256)
    except VerificationError:
        raise
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, AttributeError, OverflowError, RecursionError) as exc:
        raise VerificationError(f'malformed or unavailable PE8X artifact: {exc}') from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description='Verify completed PE8X training artifacts (internal validation only).')
    parser.add_argument('--directory', type=Path, required=True, help='completed PE8X run directory')
    parser.add_argument('--approval', type=Path, required=True, help='original PE8X training approval JSON')
    parser.add_argument('--expected-approval-sha256', help='optional canonical digest from a trusted source')
    args = parser.parse_args(argv)
    try:
        report = verify_run(args.directory, args.approval, expected_approval_sha256=args.expected_approval_sha256)
    except VerificationError as exc:
        parser.exit(1, f'PE8X verification failed: {exc}\n')
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
