"""PA-F fixed PA2 prefix, paired context-only logistic probes, internal diagnosis only."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import time

import torch
from torch.nn import functional as F
from polarenc import runner

from . import paf_analysis, paf_features, paf_head, replay
from .formal_audit import _check_path
from .formal_protocol import FormalJob, fitting_data, runtime_binding
from .formal_state import ActiveBudget, binding, finite_nonnegative, publish, require
from .pilot_protocol import _tensor_record, data_binding, digest, file_sha256

VERSION = 'pa-f-context-linear-v1'
_ROOT = Path(__file__).resolve().parents[2]
_D1_PLAN = '3f3a87e37c8f6d86547725a704c45e1424f0085a756ca8a2408acf71e92fa07b'
_D1_SUMMARY_SHA = 'b718e054fec05d4bf7b788adf5561f81acfa077eac5ba692376e5aadbfe27681'
_BUDGET, _RESERVE = 10_800, 180.
_TIMING_HEAD_N = 8192
_STAGE_BY_SPLIT = {'fit': 'train', 'internal': 'valid'}
_CODE = ('PolarAttention/polarattn/paf.py', 'PolarAttention/polarattn/paf_features.py',
         'PolarAttention/polarattn/paf_head.py', 'PolarAttention/polarattn/paf_analysis.py',
         'PolarAttention/Docs/Plans/PA-F_固定前缀新读出执行绑定.md')


def _dependencies(training, d1):
    train, signed_sources = replay._training(training)
    d1_plan = replay._read_plan(d1)
    replay._verify_plan(d1_plan, train, signed_sources)
    summary_path = d1 / 'summary.json'
    _check_path(summary_path)
    d1_summary = binding(summary_path)
    require(d1_plan['plan_id'] == d1_summary['plan_id'] == _D1_PLAN and file_sha256(summary_path) == _D1_SUMMARY_SHA
            and d1_summary['status'] == 'complete' and d1_summary['training_seal_id'] == replay._SEAL
            and d1_summary['n_units'] == 30, 'PA-F requires the exact completed D1 dependency')
    result = []
    for index, (source, cert) in enumerate(signed_sources):
        if source['mapping'] != 'pow2_l1':
            continue
        d1_path = d1 / 'units' / str(source['seed']) / f"{source['arm']}.json"
        _check_path(d1_path)
        d1_sha = file_sha256(d1_path)
        require(d1_sha == d1_summary['unit_sha256_in_plan_order'][index], 'D1 source replay counts were altered')
        d1_cell = binding(d1_path)
        old_branches = d1_cell['branches']
        old_s = old_branches['b/original']['classification']['native']['correct']
        old_m = old_branches['b/fold_both']['classification']['branch']['correct']
        require(d1_cell['binding']['identity'] == source['identity'] and
                d1_cell['binding']['checkpoint_sha256'] == cert['checkpoint_sha256'] and
                type(old_s) is int and type(old_m) is int and 0 <= old_m < old_s == cert['correct'] <= train['valid_n'],
                'D1 acceptance fails on the frozen PA-F source (expected native over fold)')
        result.append((source, cert, {'signed_correct': old_s, 'folded_correct': old_m, 'd1_unit_sha256': d1_sha}))
    require([c['seed'] for c, _, _ in result] == list(paf_analysis.SEEDS), 'expected ten paired S×pow2_l1 sources')
    return train, result


def _body(train, sources, timing):
    n = train['fit']['tensors']['train']['ids']['shape'][0]
    vn = train['valid_n']
    batch = train['inference']['batch_size']
    require(n == 60612 and vn == 6737 and batch == 64 and train['recipe']['steps'] * train['recipe']['width'] == 512,
            'PA-F requires the frozen fitted and internal split shapes')
    require(timing['synthetic_only'] is True and timing['features_device'] == 'cuda:0'
            and timing['head_dtype'] == 'cpu-fp64' and timing['synthetic_head_n'] == _TIMING_HEAD_N
            and len(timing['feature_batch_seconds']) == 3 and all(finite_nonnegative(v) and v > 0 for v in
                 [timing['head_pair_seconds'], *timing['feature_batch_seconds']]), 'malformed PA-F synthetic timing')
    batches = math.ceil(n / batch) + math.ceil(vn / batch)
    projected = 1.25 * len(sources) * (max(timing['feature_batch_seconds'])*batches + timing['head_pair_seconds']*n/_TIMING_HEAD_N) + _RESERVE
    require(projected <= _BUDGET, 'PA-F full-matrix preflight estimate exceeds cap')
    return {'kind': VERSION, 'authorization': {'text': '继续PA-F', 'scope': 'fit context-only probes; internal validation only'},
            'active_budget_seconds': _BUDGET, 'timing': timing, 'preflight_estimate_seconds': projected,
            'training_plan_id': replay._TRAIN_PLAN, 'training_seal_id': replay._SEAL, 'training_seal_file_sha256': replay._SEAL_SHA,
            'd1_plan_id': _D1_PLAN, 'd1_summary_file_sha256': _D1_SUMMARY_SHA,
            'source_sha256': {p: file_sha256(_ROOT / p) for p in _CODE}, 'runtime': train['runtime']['device'],
            'fit_fingerprint': train['fit']['dataset_sha256'], 'fit_vocab_sha256': train['fit']['vocab_sha256'],
            'batch_size': batch, 'slots': train['recipe']['steps'], 'heads': train['recipe']['heads'],
            'head_width': train['recipe']['width'] // train['recipe']['heads'], 'feature_dim': paf_head.FEATURE_DIM,
            'feature_recipe': 'mean over valid query tokens of pre-Wo context; flatten slot/head/channel; shared support',
            'head_recipe': _head_recipe(), 'majority_correct': train['majority_correct'],
            'panels': {name: {'tensors': train['fit']['tensors'][split],
                              'valid_tokens': train['fit']['metadata']['splits'][split]['valid_tokens'],
                              'n': train['fit']['tensors'][split]['ids']['shape'][0]}
                       for name, split in _STAGE_BY_SPLIT.items()},
            'sources': [{'cell': c, 'certificate_sha256': digest(cert), 'checkpoint_sha256': cert['checkpoint_sha256'],
                         'best_epoch': cert['best_epoch'], 'old_readout_d1': old} for c, cert, old in sources],
            'analysis': {'primary': 'signed minus folded internal accuracy; pair by ten source checkpoints',
                         'ci': .95, 'df': 9, 't_critical': float(paf_analysis.T95),
                         'practical_pp': float(paf_analysis.DELTA_PP), 'both_arms_readable_min_pp_above_majority': 5.}}


def _head_recipe():
    return {**paf_head.fit_recipe(), 'uses_validation': False, 'cpu_threads': 1}


class _PausedFit(RuntimeError):
    pass


@torch.inference_mode()
def _feature_timing(device, batch, length):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(214721)
        model = FormalJob(0, 'signed', 'pow2_l1').model(1024)
    model.to(device).eval()
    b = torch.arange(batch, device=device)[:, None]
    col = torch.arange(length, device=device)[None, :]
    mask = col < 1 + (b * 7 + 3) % length
    ids = torch.where(mask, 1 + (b * 31 + col * 19) % 1023, 0)
    samples = []
    torch.cuda.reset_peak_memory_stats(device)
    for t in range(4):
        torch.cuda.synchronize(device)
        start = time.monotonic()
        pair = paf_features.extract_pair(model, ids, mask, check_native=(t == 0))
        pair.signed.cpu()
        pair.folded.cpu()
        torch.cuda.synchronize(device)
        if t:
            samples.append(time.monotonic() - start)
    return samples, torch.cuda.max_memory_allocated(device)


def _timing(train, device):
    samples, memory = _feature_timing(device, train['inference']['batch_size'], train['recipe']['max_len'])
    gen = torch.Generator(device='cpu').manual_seed(214722)
    d, n = paf_head.FEATURE_DIM, _TIMING_HEAD_N
    x = torch.randn(n, 16, generator=gen)
    y = (x[:, 0] + .75*x[:, 1] + torch.randn(n, generator=gen) > 0).long()
    s, m = (x @ torch.randn(16, d, generator=gen) / 4 + .15 * torch.randn(n, d, generator=gen) for _ in range(2))
    start = time.monotonic()
    pair = paf_head.fit_pair(s, m, y, max_iter=paf_head.MAX_ITER)
    return {'synthetic_only': True, 'features_device': str(device), 'feature_batch_seconds': samples,
            'feature_peak_alloc_bytes': memory, 'head_dtype': 'cpu-fp64', 'synthetic_head_n': n,
            'head_pair_seconds': time.monotonic() - start, 'synthetic_probe_receipt': asdict(pair.receipt)}


def _paths(directory, training, d1):
    directory, training, d1 = (path.resolve() for path in (directory, training, d1))
    for upstream in (training, d1):
        replay._separate(directory, upstream)
    return directory, training, d1


def prepare(directory: Path, training: Path, d1: Path, device):
    directory, training, d1 = _paths(directory, training, d1)
    with runner.single_writer(directory):
        require(not any(p.name != '.writer.lock' for p in directory.iterdir()), 'refusing to overwrite a PA-F run')
        require(shutil.disk_usage(directory).free >= 5 * 1024**3, 'PA-F requires at least 5 GiB for train/internal context caches')
        train, sources = _dependencies(training, d1)
        require(runtime_binding(device) == train['runtime'], 'PA-F must match the frozen CUDA runtime')
        body = _body(train, sources, _timing(train, device))
        plan = {**body, 'plan_id': digest(body)}
        runner.atomic_json(directory / 'plan.json', plan)
        _status(directory, plan, 'prepared', 0)
        return plan


def _plan(directory):
    plan = runner.read_json(directory / 'plan.json')
    require(plan.get('kind') == VERSION and plan.get('active_budget_seconds') == _BUDGET
            and plan.get('plan_id') == digest({k: v for k, v in plan.items() if k != 'plan_id'}), 'invalid frozen PA-F plan')
    return plan


def _ensure(plan, train, sources):
    require(_body(train, sources, plan['timing']) == {k: v for k, v in plan.items() if k != 'plan_id'},
            'PA-F binding, code, or frozen dependency changed')


def _status(directory, plan, state, completed, *, current=None, reason=None):
    value = {'plan_id': plan['plan_id'], 'status': state, 'completed_sources': completed, 'expected_sources': 10,
             'current': current, 'reason': reason}
    runner.atomic_json(directory / 'status.json', value)
    return value


def _unit_path(directory, cell):
    return directory / 'units' / str(cell['seed'])


def _identity(plan, cell, cert):
    return {'plan_id': plan['plan_id'], 'seed': cell['seed'], 'source_arm': cell['arm'], 'source_identity': cell['identity'],
            'checkpoint_sha256': cert['checkpoint_sha256'], 'best_epoch': cert['best_epoch']}


def _save_blob(path, record):
    require(not path.exists(), f'refusing to overwrite artifact: {path}')
    runner.atomic_file(path, lambda handle: torch.save(record, handle))


def _load_blob(path):
    _check_path(path)
    value = torch.load(path, weights_only=True, map_location='cpu')
    require(type(value) is dict, 'expected a PA-F data-only tensor payload')
    return value


def _validate_features(cache, ident, plan, name):
    panel = plan['panels'][name]
    n = panel['n']
    d = plan['feature_dim']
    require(cache['binding'] == {**ident, 'split': name}, 'PA-F cache belongs to another split/source')
    require(all(t.shape == (n, d) and t.dtype == torch.float32 and t.device.type == 'cpu' and torch.isfinite(t).all().item()
                for t in (cache['signed'], cache['folded'])), 'malformed PA-F context features')
    require(cache['feature_tensor_records'] == {k: _tensor_record(cache[k]) for k in paf_analysis.ARMS}, 'context feature tensor bytes changed')
    require(all(_tensor_record(cache[k]) == panel['tensors'][k] for k in ('ids', 'labels')), 'context rows or labels differ from training split')
    require(torch.bincount(cache['labels'], minlength=2).tolist() == panel['tensors']['class_counts'], 'changed context class counts')
    count = cache['feature_counts']
    require(count['rows'] == n and count['legal_queries'] == panel['valid_tokens']
            and count['legal_queries'] <= count['legal_pairs'] <= count['legal_queries'] * 64
            and count['batches'] == math.ceil(n / plan['batch_size']) and count['native_verified_batches'] == 1
            and finite_nonnegative(count['native_context_max_abs']), 'context-only support counters do not match frozen panel')
    for name in ('q_events', 'k_events'):
        counts = count[name]
        den = count['legal_queries'] * plan['head_width']
        require(counts.shape == (plan['slots'], plan['heads']) and counts.dtype == torch.int64
                and bool((counts >= 0).all()) and bool((counts <= den).all()), 'invalid Q/K support count tensor')
    require(finite_nonnegative(cache['elapsed_seconds']) and type(cache['peak_alloc_bytes']) is int
            and cache['peak_alloc_bytes'] >= 0, 'invalid feature resources')
    return cache


@torch.inference_mode()
def _extract(path, ident, plan, name, data, model, device, should_stop):
    # Feature tensors must outlive inference mode for the optimizer; allocate
    # ordinary CPU tensors, and only detach immutable CUDA prefix computations.
    with torch.inference_mode(False):
        features = {arm: torch.empty((len(data.ids), plan['feature_dim']), dtype=torch.float32, device='cpu')
                    for arm in paf_analysis.ARMS}
    counts = {'rows': 0, 'legal_queries': 0, 'legal_pairs': 0, 'batches': 0, 'native_verified_batches': 0,
              'native_context_max_abs': None,
              **{key: torch.zeros((plan['slots'], plan['heads']), dtype=torch.int64) for key in ('q_events', 'k_events')}}
    batch = plan['batch_size']
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    for i in range(0, len(data.ids), batch):
        if should_stop():
            return None
        sl = slice(i, i + batch)
        ids, mask = data.tokens[sl].to(device), data.mask[sl].to(device)
        pair = paf_features.extract_pair(model, ids, mask, check_native=(i == 0))
        for arm in paf_analysis.ARMS:
            features[arm][sl].copy_(getattr(pair, arm).cpu())
        for key in ('rows', 'legal_queries', 'legal_pairs'):
            counts[key] += getattr(pair.counts, key)
        for key in ('q_events', 'k_events'):
            counts[key].add_(getattr(pair.counts, key).cpu())
        counts['batches'] += 1
        witness = pair.counts.native_context_max_abs
        require((witness is not None) == (i == 0), 'unexpected native feature parity receipt')
        if witness is not None:
            counts['native_verified_batches'] += 1
            counts['native_context_max_abs'] = witness
    if should_stop():
        return None
    cache = {'binding': {**ident, 'split': name}, 'ids': data.ids, 'labels': data.labels, **features,
             'feature_tensor_records': {k: _tensor_record(v) for k, v in features.items()}, 'feature_counts': counts,
             'elapsed_seconds': time.monotonic() - started, 'peak_alloc_bytes': torch.cuda.max_memory_allocated(device)}
    _validate_features(cache, ident, plan, name)
    _save_blob(path, cache)
    return _validate_features(_load_blob(path), ident, plan, name)


def _cache(path, ident, plan, name, data, model, device, should_stop):
    if path.exists():
        return _validate_features(_load_blob(path), ident, plan, name)
    return _extract(path, ident, plan, name, data, model, device, should_stop)


def _check_probes(record, ident, plan, fit_sha):
    recipe = plan['head_recipe']
    d, n = recipe['feature_dim'], plan['panels']['fit']['n']
    require(record['binding'] == {**ident, 'fit_cache_sha256': fit_sha}, 'PA-F probe bound to wrong fitting cache')
    fitted = record['receipt']
    require(fitted['n_fit'] == n and fitted['n_positive'] == plan['panels']['fit']['tensors']['class_counts'][1]
            and fitted['max_iter'] == recipe['max_iter'] and fitted['max_eval'] == recipe['max_iter']*recipe['max_eval_factor']
            and fitted['grad_l2_tol'] == recipe['grad_l2_tol'] and finite_nonnegative(record['elapsed_seconds']), 'bad PA-F probe receipt')
    for scalar, shape in ((record['center'], (d,)), (record['scale'], (d,))):
        require(scalar.dtype == torch.float64 and scalar.shape == shape and torch.isfinite(scalar).all().item(), 'invalid common scaler')
    require((record['scale'] >= recipe['std_floor']).all().item(), 'disagrees with frozen std floor')
    for arm, label in zip(paf_analysis.ARMS, ('s', 'm'), strict=True):
        w, b = record['weights'][arm]
        require(w.shape == (d,) and b.shape == () and w.dtype == b.dtype == torch.float64 and
                bool(w.isfinite().all()) and bool(b.isfinite()), 'invalid finite linear readout tensors')
        trace = fitted[label]
        require(type(trace['iterations']) is int and 0 <= trace['iterations'] <= fitted['max_iter']
                and type(trace['evaluations']) is int and 1 <= trace['evaluations'] <= fitted['max_eval']
                and type(trace['polish_steps']) is int and 0 <= trace['polish_steps'] <= recipe['polish_max_steps']
                and finite_nonnegative(trace['objective']) and finite_nonnegative(trace['grad_l2'])
                and trace['grad_l2'] <= fitted['grad_l2_tol'], 'invalid or unconverged PA-F probe')
    return record


def _fit(path, ident, plan, fit, fit_sha, should_stop):
    if path.exists():
        return _check_probes(_load_blob(path), ident, plan, fit_sha)
    start = time.monotonic()

    def check_stop():
        if should_stop():
            raise _PausedFit

    try:
        trained = paf_head.fit_pair(fit['signed'], fit['folded'], fit['labels'], max_iter=paf_head.MAX_ITER, check_stop=check_stop)
    except _PausedFit:
        return None
    record = {'binding': {**ident, 'fit_cache_sha256': fit_sha}, 'center': trained.scale.mean, 'scale': trained.scale.std,
              'weights': {'signed': (trained.s_head.weight, trained.s_head.bias), 'folded': (trained.m_head.weight, trained.m_head.bias)},
              'receipt': asdict(trained.receipt), 'elapsed_seconds': time.monotonic() - start}
    _check_probes(record, ident, plan, fit_sha)
    _save_blob(path, record)
    return record


def _margins(cache, probe, arm):
    w, b = probe['weights'][arm]
    return ((cache[arm].double() - probe['center']).div_(probe['scale']) @ w + b).tolist()


def _artifact_path(directory, seed, name):
    return directory / 'units' / str(seed) / {'fit': 'fit.pt', 'probe': 'probe.pt', 'internal': 'internal.pt'}[name]


def _verify_probe_objective(fit, probe, recipe):
    """Recompute common standardization and first-order residual, with no optimization."""
    fs, fm = (fit[a].double() for a in paf_analysis.ARMS)
    vs, ms, vm, mm = (*torch.var_mean(fs, dim=0, correction=0), *torch.var_mean(fm, dim=0, correction=0))
    pooled = (ms + mm) / 2
    sigma = ((vs + vm) / 2 + ((ms - mm) / 2).square()).sqrt().clamp_min_(recipe['std_floor'])
    require(torch.allclose(probe['center'], pooled, atol=1e-13, rtol=1e-12)
            and torch.allclose(probe['scale'], sigma, atol=1e-13, rtol=1e-12), 'common fit-only scaling did not reproduce')
    labels = fit['labels'].double()
    for arm, key, features in zip(paf_analysis.ARMS, ('s', 'm'), (fs, fm), strict=True):
        x = features.sub_(probe['center']).div_(probe['scale'])
        w, b = probe['weights'][arm]
        z = x @ w + b
        loss = float(F.softplus(z * (1 - 2*labels)).mean() + .5*recipe['ridge']*w.dot(w))
        residual = (z.sigmoid() - labels) / len(labels)
        g = x.T.mv(residual) + recipe['ridge']*w
        norm = float(torch.sqrt(g.dot(g) + residual.sum().square()))
        raw = probe['receipt'][key]
        require(math.isclose(loss, raw['objective'], rel_tol=1e-10, abs_tol=1e-10)
                and math.isclose(norm, raw['grad_l2'], rel_tol=1e-7, abs_tol=1e-10)
                and norm <= recipe['grad_l2_tol'] + 1e-12, 'probe objective or stationarity failed independent recomputation')


def _json_counts(obj):
    return {key: value.tolist() if torch.is_tensor(value) else value for key, value in obj.items()}


def _run_seed(directory, training, plan, train, cell, cert, old, data, device, should_stop):
    ident = _identity(plan, cell, cert)
    job, checkpoint = replay._checkpoint(training, train, cell, cert)
    with torch.random.fork_rng(devices=[]):
        model = job.model(train['fit']['vocab_size'])
    model.load_state_dict(checkpoint, strict=True)
    model.to(device).eval().requires_grad_(False)
    fit_path, probe_path, valid_path = (_artifact_path(directory, cell['seed'], k) for k in ('fit', 'probe', 'internal'))
    fit = _cache(fit_path, ident, plan, 'fit', data.train, model, device, should_stop)
    if fit is None or should_stop():
        return False
    fit_sha = file_sha256(fit_path)
    probe = _fit(probe_path, ident, plan, fit, fit_sha, should_stop)
    if probe is None:
        return False
    _verify_probe_objective(fit, probe, plan['head_recipe'])
    fit_counts = _json_counts(fit['feature_counts'])
    fit_resources = {k: fit[k] for k in ('elapsed_seconds', 'peak_alloc_bytes')}
    del fit
    if should_stop():
        return False
    # This is the first call which extracts any internal-validation features.
    valid = _cache(valid_path, ident, plan, 'internal', data.valid, model, device, should_stop)
    if valid is None or should_stop():
        return False
    margins = {arm: _margins(valid, probe, arm) for arm in paf_analysis.ARMS}
    labels = valid['labels'].tolist()
    unit = {'binding': ident, 'seed': cell['seed'], 'old_readout_d1': old,
            'artifact_sha256': {'fit': fit_sha, 'probe': file_sha256(probe_path), 'internal': file_sha256(valid_path)},
            'feature_counts': {'fit': fit_counts, 'internal': _json_counts(valid['feature_counts'])},
            'resources': {'fit_features': fit_resources, 'probe_seconds': probe['elapsed_seconds'],
                          'internal_features': {k: valid[k] for k in ('elapsed_seconds', 'peak_alloc_bytes')}},
            'probe_receipt': probe['receipt'], 'labels': labels, 'margins': margins,
            'internal': paf_analysis.compare(labels, margins['signed'], margins['folded'])}
    _check_result(directory, unit, plan, cell, cert, old, full=False)
    if should_stop():
        return False
    publish(_unit_path(directory, cell) / 'result.json', unit)
    return True


def _check_result(directory, unit, plan, cell, cert, old, *, full):
    ident = _identity(plan, cell, cert)
    require(unit['binding'] == ident and unit['seed'] == cell['seed'] and unit['old_readout_d1'] == old, 'PA-F seed provenance mismatch')
    labels, z = unit['labels'], unit['margins']
    require(set(z) == set(paf_analysis.ARMS), 'missing PA-F arm')
    require(_tensor_record(torch.tensor(labels, dtype=torch.int64, device='cpu')) == plan['panels']['internal']['tensors']['labels'],
            'wrong PA-F held-in label order')
    require(paf_analysis.compare(labels, z['signed'], z['folded']) == unit['internal'], 'PA-F classification counts failed independent replay')
    checks = unit['artifact_sha256']
    paths = {k: _artifact_path(directory, cell['seed'], k) for k in ('fit', 'probe', 'internal')}
    require(paths.keys() == checks.keys(), 'missing PA-F fit, probe or internal cache artifact')
    for name, path in paths.items():
        _check_path(path)
        require(file_sha256(path) == checks[name], 'PA-F referenced artifact bytes changed')
    if full:
        fit = _validate_features(_load_blob(paths['fit']), ident, plan, 'fit')
        valid = _validate_features(_load_blob(paths['internal']), ident, plan, 'internal')
        state = _check_probes(_load_blob(paths['probe']), ident, plan, checks['fit'])
        require(state['receipt'] == unit['probe_receipt'], 'optimizer receipt changed')
        require(unit['feature_counts'] == {'fit': _json_counts(fit['feature_counts']),
                                          'internal': _json_counts(valid['feature_counts'])}, 'saved feature support audit changed')
        _verify_probe_objective(fit, state, plan['head_recipe'])
        for arm in paf_analysis.ARMS:
            expected = _margins(valid, state, arm)
            require(all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) and (a > 0.) == (b > 0.)
                        for a, b in zip(expected, z[arm], strict=True)), 'cached context and linear readout did not reproduce prediction')
    return unit


def _derive(directory, plan, sources, *, full):
    rows, files = [], []
    for cell, cert, old in sources:
        path = _unit_path(directory, cell) / 'result.json'
        _check_path(path)
        unit = _check_result(directory, binding(path), plan, cell, cert, old, full=full)
        files.append(file_sha256(path))
        rows.append({k: unit[k] for k in ('seed', 'old_readout_d1', 'artifact_sha256', 'feature_counts',
                                         'probe_receipt', 'resources', 'internal')})
    summary = paf_analysis.summarize(rows, n=plan['panels']['internal']['n'], majority_correct=plan['majority_correct'])
    return {'kind': VERSION, 'plan_id': plan['plan_id'], 'status': 'complete', 'n_sources': len(rows),
            'n_probes': 2 * len(rows), 'results_sha256_in_seed_order': files, 'statistics': summary, 'sources': rows}


def run(directory: Path, training: Path, d1: Path, train_tsv: Path, device, *, approve_plan: str, resume=False,
        session_seconds=None, max_new_sources=None, stop=None):
    directory, training, d1 = _paths(directory, training, d1)
    require(max_new_sources is None or type(max_new_sources) is int and max_new_sources > 0, 'invalid max-new-sources')
    with runner.single_writer(directory):
        plan = _plan(directory)
        require(approve_plan == plan['plan_id'], 'PA-F approval must be the exact frozen plan ID')
        require(not (directory / 'summary.json').exists(), 'PA-F already published; use verify')
        require(resume == (directory / 'budget.json').exists(), 'use --resume only with the existing PA-F budget')
        budget = ActiveBudget(directory, plan, fresh=not resume, started=time.monotonic(), wall_started=time.time(),
                              session_seconds=session_seconds)
        stop = runner.DirectoryStop(stop if stop is not None else runner.Stop(), directory, resume=resume)
        done = new = 0
        current = None
        should_stop = lambda: stop.requested or budget.remaining() <= 0.

        def paused(reason):
            return _status(directory, plan, budget.stop_status(), done, current=current, reason=reason)

        try:
            train, sources = _dependencies(training, d1)
            _ensure(plan, train, sources)
            require(runtime_binding(device) == train['runtime'], 'PA-F runtime changed')
            need = []
            for cell, cert, old in sources:
                path = _unit_path(directory, cell) / 'result.json'
                if path.exists():
                    _check_result(directory, binding(path), plan, cell, cert, old, full=False)
                    done += 1
                else:
                    need.append((cell, cert, old))
            if need:
                if should_stop():
                    return paused('time cap or pause requested before fitting data')
                data = fitting_data(train_tsv)
                modeled = data_binding(data)
                modeled.pop('formal_train_rows_for_cost_only')
                require({**modeled, 'role': 'formal'} == train['fit'], 'PA-F fitting vocabulary or partitions differ from PA2')
                for cell, cert, old in need:
                    current = {'seed': cell['seed'], 'source_arm': cell['arm']}
                    if should_stop() or max_new_sources is not None and new >= max_new_sources:
                        return paused('time cap, pause, or session source limit')
                    _status(directory, plan, 'running', done, current=current)
                    if not _run_seed(directory, training, plan, train, cell, cert, old, data, device, should_stop):
                        return paused('halted during fit/internal transaction')
                    budget.commit()
                    done, new = done + 1, new + 1
                    print(f"PA-F {done}/10 committed: source seed={cell['seed']} with two converged readouts", flush=True)
            current = None
            if should_stop():
                return paused('time cap or pause before final review')
            _ensure(plan, train, sources)
            require(runtime_binding(device) == train['runtime'], 'runtime changed during PA-F')
            summary = _derive(directory, plan, sources, full=True)
            if should_stop():
                return paused('time cap or pause during final review')
            publish(directory / 'summary.json', summary)
            return _status(directory, plan, 'complete', done)
        except Exception as exc:
            _status(directory, plan, 'interrupted', done, current=current, reason=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            budget.commit(close=True)


def verify(directory: Path, training: Path, d1: Path):
    directory, training, d1 = _paths(directory, training, d1)
    # The optimizing/probing branch is never called here. Context extraction
    # is not run and no official train/dev/test text is read.
    torch.set_num_threads(1)
    plan = _plan(directory)
    train, sources = _dependencies(training, d1)
    _ensure(plan, train, sources)
    budget = binding(directory / 'budget.json')
    require(budget['plan_id'] == plan['plan_id'] and budget['limit_seconds'] == _BUDGET
            and budget['active_wall_anchor'] is None and 0. < budget['charged_seconds'] <= _BUDGET, 'PA-F budget not closed or over cap')
    summary = binding(directory / 'summary.json')
    require(_derive(directory, plan, sources, full=True) == summary, 'published PA-F differs from independent recomputation')
    stats = summary['statistics']
    return {'status': 'verified', 'plan_id': plan['plan_id'], 'n_sources': summary['n_sources'], 'n_probes': summary['n_probes'],
            'active_seconds': budget['charged_seconds'], 'summary_file_sha256': file_sha256(directory / 'summary.json'),
            'readability_gate': stats['readability_gate'], 'primary_signed_minus_folded': stats['primary_signed_minus_folded']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='which', required=True)
    for name in ('prepare', 'run', 'status', 'pause', 'verify'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--directory', type=Path, required=True)
        if name in ('prepare', 'run', 'verify'):
            cmd.add_argument('--training', type=Path, required=True)
            cmd.add_argument('--d1', type=Path, required=True)
        if name == 'run':
            cmd.add_argument('--train-tsv', type=Path, required=True)
            cmd.add_argument('--approve-plan', required=True)
            cmd.add_argument('--resume', action='store_true')
            cmd.add_argument('--session-minutes', type=float)
            cmd.add_argument('--max-new-sources', type=int)
    a = parser.parse_args(argv)
    if a.which == 'prepare':
        ready = prepare(a.directory, a.training, a.d1, runner.configure_device('cuda:0'))
        result = {k: ready[k] for k in ('plan_id', 'timing', 'active_budget_seconds', 'preflight_estimate_seconds')}
    elif a.which == 'run':
        sec = 60. * a.session_minutes if a.session_minutes is not None else None
        with runner.stop_signals() as stop:
            result = run(a.directory, a.training, a.d1, a.train_tsv, runner.configure_device('cuda:0'), approve_plan=a.approve_plan,
                         resume=a.resume, session_seconds=sec, max_new_sources=a.max_new_sources, stop=stop)
    elif a.which == 'verify':
        result = verify(a.directory, a.training, a.d1)
    elif a.which == 'status':
        result = runner.read_json(a.directory / 'status.json')
    else:
        require(runner.read_json(a.directory / 'status.json')['status'] in ('running', 'paused', 'interrupted'), 'no live or resumable PA-F run')
        runner.request_pause(a.directory)
        result = {'status': 'pause requested'}
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
