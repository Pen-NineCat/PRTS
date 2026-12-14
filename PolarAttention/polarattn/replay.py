"""Sealed PA2 D1-A/D1-B checkpoint diagnostics on internal validation only."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import time

import torch
from polarenc import runner

from . import replay_analysis, replay_kernel, replay_metrics
from .formal_audit import _check_path, verify_seal
from .formal_protocol import FormalJob, fitting_data, runtime_binding, validate_plan_identity
from .formal_state import ActiveBudget, binding, cell_directory, finite_nonnegative, publish, require, validate_record
from .pilot_protocol import canonical, data_binding, digest, file_sha256

VERSION = 'pa2-d1-frozen-replay-v1'
_REPO = Path(__file__).resolve().parents[2]
_TRAIN_PLAN = '6dcde2fb2e3748ad7803bff512052168268ec359a8cee8aa4f4ccaae43fa7ee4'
_SEAL = '29b59d2547cc159cd442b5c85fa12d50325672e57825a2a7dff21f157d755346'
_SEAL_SHA = '6b2d3a6bd021e99a7f394fcbc0d731089b3246faad52c5e54e23746fbfc0cec5'
_BUDGET = 7_200
_RESERVE = 180.
_ATOL, _RTOL = 1e-6, 1e-5
_CHUNK = 64
_BASES = ('pow2_l1', 'max_gap2', 'softmax')
_SOURCES = (
    'PolarAttention/polarattn/replay.py', 'PolarAttention/polarattn/replay_kernel.py',
    'PolarAttention/polarattn/replay_metrics.py', 'PolarAttention/polarattn/replay_analysis.py',
    'PolarAttention/Docs/Plans/PA2_D1_冻结重放执行绑定.md', 'PolarAttention/Docs/Plans/PA2_原因分析与诊断实验.md',
)


def _code():
    return {name: file_sha256(_REPO / name) for name in _SOURCES}


def _separate(directory, training):
    require(not directory.is_relative_to(training) and not training.is_relative_to(directory),
            'replay output must be separate from training')


def _training(training):
    """Recheck the PA2 training-only chain without opening any corpus."""
    for name in ('plan.json', 'status.json', 'training_seal.json'):
        _check_path(training / name)
    train = runner.read_json(training / 'plan.json')
    validate_plan_identity(train)
    require(train['plan_id'] == _TRAIN_PLAN and file_sha256(training / 'training_seal.json') == _SEAL_SHA,
            'wrong PA2 training plan or seal bytes')
    for group in ('source_sha256', 'environment_sha256'):
        for name, checksum in train['runtime'][group].items():
            p = (_REPO / name).resolve()
            require(p.is_relative_to(_REPO) and file_sha256(p) == checksum, f'frozen training file changed: {name}')
    seal = verify_seal(training, train)
    status = runner.read_json(training / 'status.json')
    require(status['status'] == 'sealed' and status['n_completed_cells'] == 90 and status['plan_id'] == _TRAIN_PLAN
            and status['seal_id'] == seal['seal_id'] == _SEAL, 'training is not the exact sealed PA2 matrix')
    sources = []
    for cell, cert in zip(train['cells'], seal['certificates'], strict=True):
        if cell['qk_mode'] != 'signed':
            continue
        receipt = cell_directory(training, cell) / 'certificate.json'
        _check_path(receipt)
        require(binding(receipt) == cert, f'bad source certificate: {receipt}')
        sources.append((cell, cert))
    require([(c['seed'], c['mapping']) for c, _ in sources] == [(i, a) for i in range(10) for a in _BASES],
            'wrong signed checkpoint matrix')
    return train, sources


def _branches(base):
    return ([f'a/{k}' for k in replay_kernel.D1A_VARIANTS if base != 'softmax' or k != 'zero_toggle']
            + [f'b/{k}' for k in replay_kernel.D1B_VARIANTS])


def _body(train, sources, timing):
    batches = math.ceil(train['valid_n'] / train['inference']['batch_size'])
    require(timing.get('synthetic_only') is True and str(timing.get('device')) == 'cuda:0'
            and set(timing['seconds_by_base']) == set(_BASES)
            and all(isinstance(samples, list) and len(samples) == 2 and
                    all(finite_nonnegative(t) and t > 0. for t in samples)
                    for samples in timing['seconds_by_base'].values()), 'invalid synthetic timing receipt')
    forecast = 1.25 * batches * 10 * sum(max(timing['seconds_by_base'][base]) for base in _BASES) + _RESERVE
    require(forecast <= _BUDGET, 'synthetic full-matrix forecast (with headroom) exceeds D1 budget; no partial pilot')
    return {'kind': VERSION, 'authorization': {'text': '开始第一，第二任务', 'scope': 'D1-A and D1-B only, no external evaluation'},
            'training_plan_id': _TRAIN_PLAN, 'training_seal_id': _SEAL, 'training_seal_file_sha256': _SEAL_SHA,
            'runtime': train['runtime']['device'], 'source_sha256': _code(), 'active_budget_seconds': _BUDGET,
            'timing': timing, 'forecast_seconds': forecast, 'batch_size': train['inference']['batch_size'],
            'query_chunk_size': _CHUNK, 'atol': _ATOL, 'rtol': _RTOL, 'permutation_seeds': list(replay_kernel.PERMUTATION_SEEDS),
            'permutation_scheme': replay_kernel.PERMUTATION_SCHEME,
            'fit_sha256': train['fit']['dataset_sha256'], 'vocab_sha256': train['fit']['vocab_sha256'],
            'dimensions': {'slots': train['recipe']['steps'], 'heads': train['recipe']['heads'],
                           'length': train['recipe']['max_len'], 'width': train['recipe']['width'],
                           'head_width': train['recipe']['width'] // train['recipe']['heads']},
            'panel': {'kind': 'formal internal validation from train.tsv, not a new holdout', 'n': train['valid_n'],
                      'valid_tokens': train['fit']['metadata']['splits']['valid']['valid_tokens'],
                      'majority_correct': train['majority_correct'], 'tensors': train['fit']['tensors']['valid']},
            'sources': [{'cell': c, 'certificate_sha256': digest(r), 'checkpoint_sha256': r['checkpoint_sha256'],
                         'best_epoch': r['best_epoch'], 'branches': _branches(c['mapping'])} for c, r in sources],
            'analysis': {'unit': 'paired checkpoint seed within trained mapping', 'pointwise_confidence': .95,
                         'primary_bases': ['pow2_l1', 'max_gap2'], 'reference_base': 'softmax',
                         'replay_is_retraining': False, 'datasets_outside_training_source': False}}


def _checkpoint(training, train, cell, cert):
    path = cell_directory(training, cell) / 'resume.pt'
    _check_path(path)
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == cert['checkpoint_sha256'], f'source checkpoint bytes changed: {path}')
    record = torch.load(BytesIO(raw), map_location='cpu', weights_only=True)
    job = FormalJob(cell['seed'], cell['qk_mode'], cell['mapping'])
    validate_record(record, cell, train, job=job, vocab_size=train['fit']['vocab_size'], complete=True)
    best = record['best']
    require((best['epoch'], best['correct'], best['n'], record['epoch'], record['completed_steps'], record['params'])
            == tuple(cert[k] for k in ('best_epoch', 'correct', 'n', 'last_epoch', 'completed_steps', 'params')),
            f'checkpoint state does not agree with the training certificate: {path}')
    require(digest([{k: v for k, v in ep.items() if k != 'elapsed_seconds'} for ep in record['history']]) ==
            cert['validation_history_sha256'], f'checkpoint history changed: {path}')
    return job, best['model']


def _accumulators(seed, base):
    return {name: replay_metrics.ReplayMetrics(seed=seed, base=base, branch=name) for name in _branches(base)}


_CHECK_FLAGS = frozenset(('native_mask', 'native_scores', 'native_deep_codes', 'native_predictions', 'native_continuous',
                          'gauge_mask', 'gauge_scores', 'gauge_deep_codes', 'gauge_predictions', 'gauge_continuous',
                          'pad_invariant', 'support', 'permutation_tails', 'finite'))


def _check_flags(checks):
    require(all(checks.get(flag) is True for flag in _CHECK_FLAGS), 'missing or failed native/gauge/PAD/support/finite replay control')
    for key, value in checks.items():
        require((type(value) is bool and value is True) or finite_nonnegative(value), f'invalid replay control {key}')


def _batch(model, ids, mask, rows, labels, seed, metrics, *, trusted_forward=False):
    record = replay_kernel.replay_batch(model, ids, mask, row_ids=rows, seed=seed, query_chunk_size=_CHUNK,
                                       atol=_ATOL, rtol=_RTOL)
    _check_flags(record.checks)
    checks = record.checks.copy()
    if trusted_forward:
        logits, _ = model(ids, mask)
        require(torch.equal(logits.argmax(-1), record.original.logits.argmax(-1))
                and torch.allclose(logits, record.original.logits, atol=_ATOL, rtol=_RTOL), 'native replay differs from untouched forward')
        checks['trusted_forward_logit_max_abs'] = float((logits - record.original.logits).abs().max().item())
    variants = {f'a/{k}': v for k, v in record.d1a.items()} | {f'b/{k}': v for k, v in record.d1b.items()}
    require(set(variants) == set(metrics), 'replay branch matrix differs from the frozen contract')
    for name in metrics:
        metrics[name].update(record.original, variants[name], labels, valid_mask=record.valid_mask,
                             deep_threshold=record.deep_threshold, embed_codes=record.embed_codes)
    return checks


@torch.inference_mode()
def _timing(train, device):
    """Synthetic rows at the actual length and batch dimensions; no corpus I/O."""
    n = train['inference']['batch_size']
    length = train['recipe']['max_len']
    ds = device
    row = torch.arange(n, device=ds)[:, None]
    col = torch.arange(length, device=ds)[None, :]
    lengths = (1 + (row * 13) % length)
    mask = col < lengths
    x = torch.where(mask, (1 + (col + row * 17) % 509).to(torch.long), 0)
    labels = (row[:, 0] % 2).to(torch.long)
    rows = row[:, 0] + 2
    times = {}
    peak_alloc, peak_reserve = 0, 0
    for base in _BASES:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(11291)
            model = FormalJob(0, 'signed', base).model(510)
        model.to(ds).eval()
        metrics = _accumulators(0, base)
        torch.cuda.reset_peak_memory_stats(ds)
        for idx in range(3):
            torch.cuda.synchronize(ds)
            start = time.monotonic()
            _batch(model, x, mask, rows + n*idx, labels, 0, metrics, trusted_forward=(idx == 0))
            torch.cuda.synchronize(ds)
            if idx == 1:
                times[base] = []
            if idx:
                times[base].append(time.monotonic() - start)
        for accumulator in metrics.values():
            replay_metrics.validate_metrics(accumulator.finalize(), n_rows=3 * n)
        peak_alloc = max(peak_alloc, torch.cuda.max_memory_allocated(ds))
        peak_reserve = max(peak_reserve, torch.cuda.max_memory_reserved(ds))
    return {'synthetic_only': True, 'device': str(ds), 'seconds_by_base': times,
            'synthetic_peak_alloc_bytes': peak_alloc, 'synthetic_peak_reserved_bytes': peak_reserve}


def prepare(directory: Path, training: Path, device) -> dict:
    directory, training = directory.resolve(), training.resolve()
    _separate(directory, training)
    with runner.single_writer(directory):
        require(not any(p.name != '.writer.lock' for p in directory.iterdir()), 'refusing to overwrite a replay directory')
        train, sources = _training(training)
        require(runtime_binding(device) == train['runtime'], 'replay device or training runtime differs from its frozen record')
        plan = _body(train, sources, _timing(train, device))
        plan = {**plan, 'plan_id': digest(plan)}
        runner.atomic_json(directory / 'plan.json', plan)
        _status(directory, plan, 'prepared', 0)
        return plan


def _read_plan(directory):
    plan = runner.read_json(directory / 'plan.json')
    body = {k: v for k, v in plan.items() if k != 'plan_id'}
    require(plan.get('plan_id') == digest(body) and plan.get('kind') == VERSION
            and plan.get('active_budget_seconds') == _BUDGET, 'invalid frozen replay plan')
    return plan


def _verify_plan(plan, train, sources):
    body = {k: v for k, v in plan.items() if k != 'plan_id'}
    require(_body(train, sources, plan['timing']) == body, 'replay code, source binding or plan changed')


def _status(directory, plan, state, n, *, current=None, reason=None):
    result = {'plan_id': plan['plan_id'], 'status': state, 'completed': n, 'expected': len(plan['sources']),
              'current': current, 'reason': reason}
    runner.atomic_json(directory / 'status.json', result)
    return result


def _cell_path(directory, cell):
    return directory / 'units' / str(cell['seed']) / f"{cell['arm']}.json"


def _binding(plan, cell, cert):
    return {k: cell[k] for k in ('seed', 'arm', 'identity')} | {
        'replay_plan_id': plan['plan_id'], 'checkpoint_sha256': cert['checkpoint_sha256'],
        'best_epoch': cert['best_epoch'], 'panel_ids_sha256': plan['panel']['tensors']['ids']['sha256'],
    }


def _unit_write(path, unit):
    data = {**unit, 'sha256': digest(unit)}
    runner.atomic_file(path, lambda out: out.write(canonical(data) + b'\n'))


def _check_unit(unit, plan, cell, cert):
    require(set(unit) == {'binding', 'batches', 'controls', 'resources', 'branches'}
            and unit['binding'] == _binding(plan, cell, cert), 'replay unit identity or shape disagreement')
    batches = math.ceil(plan['panel']['n'] / plan['batch_size'])
    require(type(unit['batches']) is int and unit['batches'] == batches, 'wrong number of replay batches')
    _check_flags(unit['controls'])
    require(finite_nonnegative(unit['controls'].get('trusted_forward_logit_max_abs')),
            'reference forward probe receipt missing')
    require(unit['branches'].keys() == set(_branches(cell['mapping'])), 'replay unit lacks prescribed branches')
    variants = unit['branches']
    native = variants['b/original']['classification']['native']
    for name, row in variants.items():
        require((row['seed'], row['base'], row['branch']) == (cell['seed'], cell['mapping'], name)
                and row['dimensions'] == plan['dimensions'] and row['valid_tokens'] == plan['panel']['valid_tokens'],
                'metric record bound to wrong unit or panel shape')
        n = plan['panel']['n']
        replay_metrics.validate_metrics(row, n_rows=n)
        c = row['classification']
        require(c['native'] == native and native['correct'] == cert['correct']
                and [c['negative'], c['positive']] == plan['panel']['tensors']['class_counts'],
                'native correctness, histogram or labels differ from certified panel or native replay')
        if name.startswith('a/'):
            require(all(bucket['score_changed'] == 0 and bucket['score_sign_changed'] == 0
                        for bucket in row['length_buckets'].values()), 'D1-A changed fixed scores')
        if name == 'b/fold_both':
            require(all(b['branch']['score_negative'] == 0 for b in row['length_buckets'].values()),
                    'dual-sided folding generated negative scores')
        if name == 'b/original':
            require(c['paired']['prediction_flips'] == 0 and row['deep']['hard_flips'] == 0
                    and c['native'] == c['branch'] and c['paired']['mean_abs_margin_shift'] == 0.,
                    'original control replay produced a decision or code change')
    for a, b in ((replay_analysis.PP, replay_analysis.PX), (replay_analysis.XP, replay_analysis.XX),
                 (replay_analysis.PP, 'a/abs_p')):
        for label, group in variants[a]['length_buckets'].items():
            other = variants[b]['length_buckets'][label]
            require(group['rows'] == other['rows'], 'fixed-mass legal row denominators disagree')
            if group['rows']:
                require(math.isclose(group['branch']['mean_abs_row_mass'], other['branch']['mean_abs_row_mass'],
                                     abs_tol=_ATOL, rel_tol=_RTOL), 'D1-A fixed mass did not reconcile')
    require(set(unit['resources']) == {'elapsed_seconds', 'peak_alloc_bytes', 'peak_reserved_bytes'}
            and all(finite_nonnegative(v) for v in unit['resources'].values()), 'bad source resource measurements')
    return unit


@torch.inference_mode()
def _run_unit(directory, training, plan, train, cell, cert, valid, device, should_stop):
    begin = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    job, state = _checkpoint(training, train, cell, cert)
    with torch.random.fork_rng(devices=[]):
        model = job.model(train['fit']['vocab_size'])
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    metrics = _accumulators(cell['seed'], cell['mapping'])
    changes = {}
    batches = 0
    for start in range(0, len(valid.ids), job.batch_size):
        if should_stop():
            return False
        s = slice(start, start + job.batch_size)
        ids, x, mask, labels = (t[s].to(device) for t in (valid.ids, valid.tokens, valid.mask, valid.labels))
        checks = _batch(model, x, mask, ids, labels, cell['seed'], metrics, trusted_forward=(start == 0))
        for k, v in checks.items():
            if type(v) is bool:
                changes[k] = changes.get(k, True) and v
            else:
                changes[k] = max(changes.get(k, 0.), v)
        batches += 1
    if should_stop():
        return False
    result = {'binding': _binding(plan, cell, cert), 'batches': batches, 'controls': changes,
              'resources': {'elapsed_seconds': time.monotonic() - begin,
                            'peak_alloc_bytes': torch.cuda.max_memory_allocated(device),
                            'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)},
              'branches': {name: acc.finalize() for name, acc in metrics.items()}}
    _check_unit(result, plan, cell, cert)
    if should_stop():
        return False
    _unit_write(_cell_path(directory, cell), result)
    return True


def _extract_endpoints(row):
    result = replay_metrics.contrast_values(row)
    result['k_permutation_changed_fraction'] = row['k_permutation']['changed_fraction']
    for label, bucket in row['length_buckets'].items():
        for metric in ('mean_abs_row_mass', 'mean_context_rms', 'mean_cancellation'):
            result[f'bucket/{label}/{metric}'] = bucket['branch'][metric]
        result[f'bucket/{label}/context_cosine_vs_native'] = bucket['paired']['mean_context_cosine']
    return result


def _derive(directory, plan, sources):
    extracts = []
    receipts = []
    for cell, cert in sources:
        path = _cell_path(directory, cell)
        _check_path(path)
        unit = _check_unit(binding(path), plan, cell, cert)
        receipts.append(file_sha256(path))
        extracts.append({'seed': cell['seed'], 'base': cell['mapping'], 'correct': cert['correct'],
                         'best_epoch': cert['best_epoch'], 'resources': unit['resources'], 'controls': unit['controls'],
                         'branches': {name: _extract_endpoints(row) for name, row in unit['branches'].items()}})
    return {'kind': VERSION, 'status': 'complete', 'plan_id': plan['plan_id'], 'training_seal_id': _SEAL,
            'n_units': len(extracts), 'panel': plan['panel'], 'unit_sha256_in_plan_order': receipts,
            'analysis': replay_analysis.summarize(extracts), 'sources': extracts}


def run(directory: Path, training: Path, train_tsv: Path, device, *, approve_plan: str, resume=False,
        stop=None, session_seconds=None, max_new_cells=None):
    directory, training = directory.resolve(), training.resolve()
    _separate(directory, training)
    require(max_new_cells is None or type(max_new_cells) is int and max_new_cells > 0, 'max-new-cells must be positive')
    with runner.single_writer(directory):
        plan = _read_plan(directory)
        require(approve_plan == plan['plan_id'], 'approval must name the exact prepared D1 replay plan id')
        require(not (directory / 'summary.json').exists(), 'replay already published; use verify')
        require(resume == (directory / 'budget.json').exists(), 'use --resume only with an existing D1 budget')
        budget = ActiveBudget(directory, plan, started=time.monotonic(), wall_started=time.time(), fresh=not resume,
                              session_seconds=session_seconds)
        stop = runner.DirectoryStop(stop if stop is not None else runner.Stop(), directory, resume=resume)
        done, new, current = 0, 0, None
        should_stop = lambda: stop.requested or budget.remaining() <= 0.

        def paused(reason):
            return _status(directory, plan, budget.stop_status(), done, current=current, reason=reason)

        try:
            train, sources = _training(training)
            _verify_plan(plan, train, sources)
            require(runtime_binding(device) == train['runtime'], 'replay runtime changed')
            left = []
            for cell, cert in sources:
                p = _cell_path(directory, cell)
                if p.exists():
                    _check_path(p)
                    _check_unit(binding(p), plan, cell, cert)
                    done += 1
                else:
                    left.append((cell, cert))
            if left:
                if should_stop():
                    return paused('time cap or pause requested before internal data preparation')
                bundle = fitting_data(train_tsv)
                fit = data_binding(bundle)
                fit.pop('formal_train_rows_for_cost_only')
                require({**fit, 'role': 'formal'} == train['fit'] and len(bundle.valid.ids) == plan['panel']['n'],
                        'misbound vocabulary, fitting data or internal validation')
                for cell, cert in left:
                    current = {k: cell[k] for k in ('seed', 'arm')}
                    if should_stop() or max_new_cells is not None and new >= max_new_cells:
                        return paused('time cap, pause request or session cell limit')
                    _status(directory, plan, 'running', done, current=current)
                    if not _run_unit(directory, training, plan, train, cell, cert, bundle.valid, device, should_stop):
                        return paused('halted within source cell; cell not committed')
                    budget.commit()
                    done, new = done + 1, new + 1
                    print(f"D1 {done}/{len(sources)} committed: seed={cell['seed']} {cell['arm']}", flush=True)
            current = None
            if should_stop():
                return paused('time cap or pause requested before final review')
            _verify_plan(plan, train, sources)
            require(runtime_binding(device) == train['runtime'], 'runtime changed during replay')
            summary = _derive(directory, plan, sources)
            if should_stop():
                return paused('time cap or pause requested during final review')
            publish(directory / 'summary.json', summary)
            return _status(directory, plan, 'complete', done)
        except Exception as exc:
            _status(directory, plan, 'interrupted', done, current=current, reason=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            budget.commit(close=True)


def verify(directory: Path, training: Path) -> dict:
    directory, training = directory.resolve(), training.resolve()
    _separate(directory, training)
    plan = _read_plan(directory)
    train, sources = _training(training)
    _verify_plan(plan, train, sources)
    budget = binding(directory / 'budget.json')
    require(budget['plan_id'] == plan['plan_id'] and budget['active_wall_anchor'] is None
            and budget['limit_seconds'] == _BUDGET and 0. < budget['charged_seconds'] <= _BUDGET, 'bad final replay budget')
    summary = binding(directory / 'summary.json')
    require(_derive(directory, plan, sources) == summary, 'published summary differs from raw unit recomputation')
    counts = [len(s['branches']) for s in summary['sources']]
    return {'status': 'verified', 'plan_id': plan['plan_id'], 'n_units': len(counts), 'n_branch_records': sum(counts),
            'n_internal_rows': summary['panel']['n'], 'active_seconds': budget['charged_seconds'],
            'summary_file_sha256': file_sha256(directory / 'summary.json')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'run', 'status', 'pause', 'verify'):
        cmd = cmds.add_parser(name)
        cmd.add_argument('--directory', required=True, type=Path)
        if name in ('prepare', 'run', 'verify'):
            cmd.add_argument('--training', required=True, type=Path)
        if name == 'run':
            cmd.add_argument('--train-tsv', required=True, type=Path)
            cmd.add_argument('--approve-plan', required=True)
            cmd.add_argument('--resume', action='store_true')
            cmd.add_argument('--session-minutes', type=float)
            cmd.add_argument('--max-new-cells', type=int)
    a = parser.parse_args(argv)
    if a.command == 'prepare':
        prepared = prepare(a.directory, a.training, runner.configure_device('cuda:0'))
        result = {k: prepared[k] for k in ('plan_id', 'forecast_seconds', 'active_budget_seconds', 'timing')}
    elif a.command == 'run':
        seconds = None if a.session_minutes is None else 60. * a.session_minutes
        with runner.stop_signals() as stop:
            result = run(a.directory, a.training, a.train_tsv, runner.configure_device('cuda:0'), approve_plan=a.approve_plan,
                         resume=a.resume, stop=stop, session_seconds=seconds, max_new_cells=a.max_new_cells)
    elif a.command == 'verify':
        result = verify(a.directory, a.training)
    elif a.command == 'status':
        result = runner.read_json(a.directory / 'status.json')
    else:
        state = runner.read_json(a.directory / 'status.json')
        require(state['status'] in ('running', 'paused', 'interrupted'), 'no running or resumable D1 replay')
        runner.request_pause(a.directory)
        result = {'status': 'pause requested'}
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
