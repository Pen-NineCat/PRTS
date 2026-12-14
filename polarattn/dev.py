"""PA2 fixed official SST-2 dev: separate freeze, score, pause and offline verification."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time

import torch
from polarenc import runner

from . import dev_panel, dev_review, dev_stats
from .formal_audit import _check_path, summarize_audits, verify_seal
from .formal_protocol import FormalJob, fitting_data, runtime_binding, validate_plan_identity
from .formal_state import ActiveBudget, binding, cell_directory, finite_nonnegative, publish, require, validate_record
from .pilot_protocol import data_binding, digest, file_sha256

VERSION = 'pa2-sst2-dev-v1'
_TRAIN_PLAN = '6dcde2fb2e3748ad7803bff512052168268ec359a8cee8aa4f4ccaae43fa7ee4'
_TRAIN_SEAL = '29b59d2547cc159cd442b5c85fa12d50325672e57825a2a7dff21f157d755346'
_TRAIN_SEAL_SHA = '6b2d3a6bd021e99a7f394fcbc0d731089b3246faad52c5e54e23746fbfc0cec5'
_AUTHORIZATION = '继续下一步评估官方dev'
_REPO = Path(__file__).resolve().parents[2]
_SOURCES = ('PolarAttention/polarattn/dev.py', 'PolarAttention/polarattn/dev_panel.py',
            'PolarAttention/polarattn/dev_stats.py', 'PolarAttention/polarattn/dev_review.py',
            'PolarAttention/Docs/Plans/PA2_官方dev评估绑定.md',
            'PolarAttention/Docs/Plans/PA0-2_注意力冻结实验方案.md')


def _code():
    return {name: file_sha256(_REPO / name) for name in _SOURCES}


def _disjoint(directory, training):
    require(not directory.is_relative_to(training) and not training.is_relative_to(directory),
            'score and training directories must be disjoint')


def _training(training):
    for name in ('plan.json', 'training_seal.json', 'status.json'):
        _check_path(training / name)
    plan = runner.read_json(training / 'plan.json')
    validate_plan_identity(plan)
    require(plan['plan_id'] == _TRAIN_PLAN and file_sha256(training / 'training_seal.json') == _TRAIN_SEAL_SHA,
            'only the authorized PA2 training plan and sealed artifacts may be scored')
    for group in ('source_sha256', 'environment_sha256'):
        for name, checksum in plan['runtime'][group].items():
            source = (_REPO / name).resolve()
            require(source.is_relative_to(_REPO) and file_sha256(source) == checksum, f'frozen training file changed: {name}')
    seal = verify_seal(training, plan)
    status = runner.read_json(training / 'status.json')
    require(seal['seal_id'] == _TRAIN_SEAL and status.get('status') == 'sealed'
            and status.get('plan_id') == _TRAIN_PLAN and status.get('seal_id') == _TRAIN_SEAL
            and status.get('n_completed_cells') == len(plan['cells']) == 90, 'training status or seal not complete')
    # The generic seal verifier can work from an embedded certificate when
    # its sidecar is absent; here the 90 actual issued sidecars are mandatory.
    for cell, cert in zip(plan['cells'], seal['certificates'], strict=True):
        receipt = cell_directory(training, cell) / 'certificate.json'
        _check_path(receipt)
        require(binding(receipt) == cert, f'issued certificate disagrees with the seal: {receipt}')
    return plan, seal


def _plan(train, seal):
    # PA1-measured per-arm full internal audit reserves (already include 25%
    # headroom) are deliberately not scaled down for the smaller dev panel.
    reserve = train['pilot']['audit_reserve_seconds']
    forecast = sum(reserve[cell['arm']] for cell in train['cells']) + 300.
    require(0 < forecast <= train['inference']['active_budget_seconds'] == 14_400, 'evaluation cost forecast exceeds cap')
    body = {'kind': VERSION, 'authorization': {'text': _AUTHORIZATION, 'scope': 'official dev only'},
            'training_plan_id': train['plan_id'], 'training_seal_id': seal['seal_id'], 'training_seal_sha256': _TRAIN_SEAL_SHA,
            'training_exposure_passed': seal['result']['exposure_passed'], 'runtime': train['runtime']['device'],
            'fit_fingerprint': train['fit']['dataset_sha256'], 'training_vocab_sha256': train['fit']['vocab_sha256'],
            'cells': train['cells'], 'registry': train['registry'], 'inference': train['inference'], 'analysis': train['analysis'],
            'source_sha256': _code(), 'active_budget_seconds': train['inference']['active_budget_seconds'],
            'preopening_forecast_seconds': forecast,
            'forecast_basis': 'PA1 full internal audit per-arm reserve times ten seeds, plus 300 s fixed overhead'}
    return {**body, 'plan_id': digest(body)}


def prepare(directory: Path, training: Path, device) -> dict:
    directory, training = directory.resolve(), training.resolve()
    _disjoint(directory, training)
    with runner.single_writer(directory):
        require(not any(p.name != '.writer.lock' for p in directory.iterdir()), 'refusing to overwrite an evaluation directory')
        train, seal = _training(training)
        require(runtime_binding(device) == train['runtime'], 'evaluation runtime differs from frozen training')
        plan = _plan(train, seal)
        runner.atomic_json(directory / 'plan.json', plan)
        _status(directory, plan, 'prepared', 0)
    return plan


def _status(directory, plan, state, n, *, current=None, reason=None):
    row = {'plan_id': plan['plan_id'], 'status': state, 'completed': n, 'expected': len(plan['cells']),
           'current': current, 'reason': reason}
    runner.atomic_json(directory / 'status.json', row)
    return row


def _checkpoint(training, train, cell, certificate, *, validate):
    job = FormalJob(cell['seed'], cell['qk_mode'], cell['mapping'])
    path = cell_directory(training, cell) / 'resume.pt'
    _check_path(path)
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == certificate['checkpoint_sha256'], f'checkpoint changed: {path}')
    record = torch.load(BytesIO(raw), map_location='cpu', weights_only=True)
    if validate:
        validate_record(record, cell, train, job=job, vocab_size=train['fit']['vocab_size'], complete=True)
        require({k: record['best'][src] for k, src in (('best_epoch', 'epoch'), ('correct', 'correct'), ('n', 'n'))}
                == {k: certificate[k] for k in ('best_epoch', 'correct', 'n')}, f'best state disagrees with certificate: {path}')
        require(record['epoch'] == certificate['last_epoch'] and record['completed_steps'] == certificate['completed_steps']
                and all(record[k] == certificate[k] for k in ('params', 'peak_alloc_bytes', 'peak_reserved_bytes')),
                f'final state disagrees with certificate: {path}')
        history = record['history']
        require(digest([{k: v for k, v in row.items() if k != 'elapsed_seconds'} for row in history])
                == certificate['validation_history_sha256'], f'validation history changed: {path}')
        return {'seed': cell['seed'], 'arm': cell['arm'], 'history': history, 'best_epoch': certificate['best_epoch'],
                'active_seconds': record['active_seconds'], 'peak_alloc_bytes': record['peak_alloc_bytes'],
                'peak_reserved_bytes': record['peak_reserved_bytes']}
    return job, record['best']['model']


def _unit_path(directory, cell):
    return directory / 'units' / str(cell['seed']) / f"{cell['arm']}.json"


def _unit_binding(plan, cell, cert, panel):
    return {k: cell[k] for k in ('seed', 'arm', 'identity')} | {
        'eval_plan_id': plan['plan_id'], 'checkpoint_sha256': cert['checkpoint_sha256'],
        'best_epoch': cert['best_epoch'], 'panel_sha256': digest(panel)}


def _check_unit(unit, plan, cell, cert, panel):
    require(set(unit) == {'binding', 'rows', 'counts', 'quantizers', 'mixing', 'resources'}
            and unit['binding'] == _unit_binding(plan, cell, cert, panel), 'score unit binding or schema mismatch')
    dev_panel.check_rows(unit['rows'], panel)
    require(unit['counts'] == dev_panel.counts(unit['rows']), 'per-unit counts do not recompute')
    require(set(unit['resources']) == {'elapsed_seconds', 'peak_alloc_bytes', 'peak_reserved_bytes'}
            and all(finite_nonnegative(v) for v in unit['resources'].values()), 'invalid evaluation resource record')
    return unit


def _check_panel(panel, plan):
    registry = plan['registry']
    rows = panel['rows']
    require(len(rows) == registry['n'] and panel['member_sha256'] == registry['raw_sha256']
            and panel['overlap_scope'] == dev_panel.OVERLAP, 'saved panel metadata changed')
    counts = [0, 0]
    for physical_id, row in enumerate(rows, 2):
        require(isinstance(row, list) and len(row) == 3 and type(row[0]) is int and row[0] == physical_id
                and type(row[1]) is int and row[1] in (0, 1) and type(row[2]) is bool, 'saved panel order or types changed')
        counts[row[1]] += 1
    require(counts == panel['class_counts'] == registry['class_counts'], 'saved panel labels changed')


def _tables(units, panel):
    full, without = {}, {}
    keep = [not row[2] for row in panel['rows']]
    for u in units:
        seed, arm = u['binding']['seed'], u['binding']['arm']
        full.setdefault(seed, {})[arm] = u['counts']
        without.setdefault(seed, {})[arm] = dev_panel.counts([row for row, inc in zip(u['rows'], keep, strict=True) if inc])

    def table(metrics, n, *, primary):
        raw = {seed: {arm: values['correct'] for arm, values in block.items()} for seed, block in metrics.items()}
        stat = dev_stats.summarize(raw, n_rows=n) if n else None
        if stat and not primary:
            stat['primary'].pop('family_confidence')
            for comparison in stat['primary']['comparisons'].values():
                comparison.pop('verdict')
        return {'n': n, 'counts': {str(seed): block for seed, block in metrics.items()}, 'statistics': stat,
                'role': 'preregistered main panel' if primary else 'descriptive exact-fit-text overlap sensitivity'}

    return table(full, len(keep), primary=True), table(without, sum(keep), primary=False)


def _derive(directory, plan, train, seal):
    panel = binding(directory / 'panel.json')
    _check_panel(panel, plan)
    units, audited, receipts = [], [], []
    trace = binding(directory / 'training_trace.json')
    require(trace['plan_id'] == plan['plan_id'] and len(trace['cells']) == len(train['cells']), 'bad training trace binding')
    for cell, cert, tr in zip(train['cells'], seal['certificates'], trace['cells'], strict=True):
        path = _unit_path(directory, cell)
        unit = _check_unit(binding(path), plan, cell, cert, panel)
        receipts.append(file_sha256(path))
        units.append(unit)
        audited.append({k: cert[k] for k in ('seed', 'qk_mode', 'mapping', 'params', 'completed_steps')} |
                       {'audit': {'n': unit['counts']['n'], 'correct': unit['counts']['correct'], 'best_epoch': cert['best_epoch'],
                                  'quantizers': unit['quantizers'], 'mixing': unit['mixing']}})
        require((tr['seed'], tr['arm'], tr['best_epoch']) == (cert['seed'], cert['arm'], cert['best_epoch'])
                and digest([{k: v for k, v in row.items() if k != 'elapsed_seconds'} for row in tr['history']])
                == cert['validation_history_sha256'] and all(tr[k] == cert[k] for k in ('peak_alloc_bytes', 'peak_reserved_bytes')),
                'saved training curves disagree with the certificate')
    # Same validated integer exposure rules as internal evaluation; only the
    # denominator and underlying counts come from the dev panel here.
    exposure = summarize_audits(audited, {**train, 'valid_n': plan['registry']['n']})
    full, without = _tables(units, panel)
    audit = dev_review.review(units, panel, full, without, t_critical=plan['analysis']['t_critical'],
                              delta_pp=plan['analysis']['delta_pp'])
    resource = {'sum_cell_seconds': sum(u['resources']['elapsed_seconds'] for u in units),
                **{k: max(u['resources'][k] for u in units) for k in ('peak_alloc_bytes', 'peak_reserved_bytes')}}
    return {'status': 'complete', 'kind': VERSION, 'plan_id': plan['plan_id'], 'training_seal_id': seal['seal_id'],
            'n_units': len(units), 'unit_file_sha256_in_plan_order': receipts, 'panel_sha256': digest(panel),
            'training_trace_sha256': digest(trace), 'full': full, 'without_overlap': without,
            'overlap': {'scope': panel['overlap_scope'], 'n_rows': full['n'] - without['n'],
                        'n_normalized_texts': panel['matched_normalized_texts']}, 'resources': resource,
            'exposure': exposure, 'training_exposure_passed': plan['training_exposure_passed'], 'independent_review': audit}


def score(directory: Path, training: Path, device, *, approve_plan: str, train_tsv: Path, archive: Path,
          resume: bool = False, stop=None, session_seconds=None):
    directory, training = directory.resolve(), training.resolve()
    _disjoint(directory, training)
    with runner.single_writer(directory):
        plan = runner.read_json(directory / 'plan.json')
        require(approve_plan == plan.get('plan_id'), 'official dev requires the exact prepared evaluation plan ID')
        require(plan.get('kind') == VERSION and approve_plan == digest({k: v for k, v in plan.items() if k != 'plan_id'})
                and plan.get('active_budget_seconds') == 14_400, 'invalid frozen dev evaluation plan')
        require(not (directory / 'summary.json').exists(), 'evaluation already published; use verify')
        require(resume == (directory / 'budget.json').exists(), 'use --resume only with an existing evaluation budget')
        budget = ActiveBudget(directory, plan, started=time.monotonic(), wall_started=time.time(), fresh=not resume,
                              session_seconds=session_seconds)
        stop = runner.DirectoryStop(stop if stop is not None else runner.Stop(), directory, resume=resume)
        done, current = 0, None
        should_stop = lambda: stop.requested or budget.remaining() <= 0.

        def paused():
            return _status(directory, plan, budget.stop_status(), done, current=current,
                           reason='pause requested' if stop.requested else 'time cap')

        try:
            train, seal = _training(training)
            require(_plan(train, seal) == plan and runtime_binding(device) == train['runtime'],
                    'evaluation binding, source, or runtime changed')
            data = fitting_data(train_tsv)
            fit = data_binding(data)
            fit.pop('formal_train_rows_for_cost_only')
            require({**fit, 'role': 'formal'} == train['fit'], 'evaluation fitting data or vocabulary changed')
            pairs = list(zip(plan['cells'], seal['certificates'], strict=True))
            trace = []
            _status(directory, plan, 'checking_training', 0)
            for cell, cert in pairs:
                if should_stop():
                    return paused()
                trace.append(_checkpoint(training, train, cell, cert, validate=True))
            trace_path = directory / 'training_trace.json'
            trace = {'plan_id': plan['plan_id'], 'cells': trace}
            if trace_path.exists():
                require(binding(trace_path) == trace, 'training trace changed on resume')
            else:
                publish(trace_path, trace)
            panel_path = directory / 'panel.json'
            saved = binding(panel_path) if panel_path.exists() else None
            if saved is not None:
                _check_panel(saved, plan)
            incomplete = []
            for cell, cert in pairs:
                path = _unit_path(directory, cell)
                if path.exists():
                    require(saved is not None, 'score unit exists without a committed panel')
                    _check_unit(binding(path), plan, cell, cert, saved)
                    done += 1
                else:
                    incomplete.append((cell, cert))
            if incomplete:
                if should_stop():
                    return paused()
                texts = dev_panel.training_texts(train_tsv, data)
                if should_stop():
                    return paused()
                # The first held-out I/O. No other member is opened.
                registry = plan['registry']
                raw = dev_panel._read_member(archive, registry)
                panel, x, mask = dev_panel.encode_panel(raw, registry, data.vocab, train['recipe']['max_len'], texts)
                _check_panel(panel, plan)
                if saved is not None:
                    require(saved == panel, 'official panel re-encoding changed on resume')
                else:
                    publish(panel_path, panel)
                for cell, cert in incomplete:
                    current = {k: cell[k] for k in ('seed', 'arm')}
                    if should_stop():
                        return paused()
                    _status(directory, plan, 'scoring', done, current=current)
                    clock = time.monotonic()
                    torch.cuda.reset_peak_memory_stats(device)
                    job, weights = _checkpoint(training, train, cell, cert, validate=False)
                    unit = dev_panel.infer(job, data.vocab_size, weights, device, panel, x, mask, should_stop)
                    if unit is None or should_stop():
                        return paused()
                    unit.update(binding=_unit_binding(plan, cell, cert, panel),
                                resources={'elapsed_seconds': time.monotonic() - clock,
                                           'peak_alloc_bytes': torch.cuda.max_memory_allocated(device),
                                           'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)})
                    _check_unit(unit, plan, cell, cert, panel)
                    publish(_unit_path(directory, cell), unit)
                    budget.commit()
                    done += 1
                    print(f"PA2 dev {done}/{len(pairs)} committed: seed={cell['seed']} {cell['arm']}", flush=True)
            current = None
            if should_stop():
                return paused()
            require(runtime_binding(device) == train['runtime'] and _code() == plan['source_sha256'],
                    'runtime or evaluation code changed during scoring')
            summary = _derive(directory, plan, train, seal)
            if should_stop():
                return paused()
            publish(directory / 'summary.json', summary)
            return _status(directory, plan, 'complete', done)
        except Exception as exc:
            _status(directory, plan, 'interrupted', done, current=current, reason=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            budget.commit(close=True)


def verify(directory: Path, training: Path) -> dict:
    directory, training = directory.resolve(), training.resolve()
    _disjoint(directory, training)
    plan = runner.read_json(directory / 'plan.json')
    train, seal = _training(training)
    require(_plan(train, seal) == plan, 'evaluation plan or program changed')
    published = binding(directory / 'summary.json')
    require(_derive(directory, plan, train, seal) == published, 'published summary does not match independent replay')
    budget = binding(directory / 'budget.json')
    require(budget['plan_id'] == plan['plan_id'] and budget['limit_seconds'] == plan['active_budget_seconds']
            and budget['active_wall_anchor'] is None and 0 < budget['charged_seconds'] <= budget['limit_seconds'],
            'evaluation budget ledger not closed or no longer within cap')
    return {'status': 'verified', 'plan_id': plan['plan_id'], 'training_seal_id': seal['seal_id'],
            'n_units': published['n_units'], 'summary_sha256': file_sha256(directory / 'summary.json'),
            'active_seconds': budget['charged_seconds'], 'dev_exposure_passed': published['exposure']['exposure_passed'],
            'n_exposure_failures': len(published['exposure']['failures']), 'independent_review': published['independent_review']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'score', 'pause', 'status', 'verify'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--directory', type=Path, required=True)
        if name in ('prepare', 'score', 'verify'):
            cmd.add_argument('--training', type=Path, required=True)
        if name == 'score':
            cmd.add_argument('--approve-plan', required=True)
            cmd.add_argument('--train-tsv', type=Path, required=True)
            cmd.add_argument('--archive', type=Path, required=True)
            cmd.add_argument('--resume', action='store_true')
            cmd.add_argument('--session-minutes', type=float)
    args = parser.parse_args(argv)
    match args.command:
        case 'prepare':
            plan = prepare(args.directory, args.training, runner.configure_device('cuda:0'))
            result = {k: plan[k] for k in ('plan_id', 'training_seal_id', 'preopening_forecast_seconds', 'active_budget_seconds')}
        case 'score':
            cap = None if args.session_minutes is None else args.session_minutes * 60.
            with runner.stop_signals() as stop:
                result = score(args.directory, args.training, runner.configure_device('cuda:0'), approve_plan=args.approve_plan,
                               train_tsv=args.train_tsv, archive=args.archive, resume=args.resume, stop=stop, session_seconds=cap)
        case 'pause':
            require(runner.read_json(args.directory / 'status.json')['status'] in
                    ('checking_training', 'scoring', 'paused', 'interrupted'), 'no active or resumable PA2 dev run')
            runner.request_pause(args.directory)
            result = {'status': 'pause requested'}
        case 'status':
            result = runner.read_json(args.directory / 'status.json')
        case 'verify':
            result = verify(args.directory, args.training)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
