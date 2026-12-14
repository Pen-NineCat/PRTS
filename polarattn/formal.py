"""PA2 registration, training and read-only verification. No real scoring entry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

import torch
from polarenc import runner

from .auditing import audit_best
from .formal_audit import summarize_audits, verify_seal
from .formal_protocol import (
    REGULARIZER, VERSION, FormalJob, build_plan, fitting_data, pilot_binding, runtime_binding,
    validate_plan_identity,
)
from .formal_state import (
    CELL_KEYS, ActiveBudget, binding, cell_directory, certify_cell, existing_audit, finite_nonnegative,
    known_certificate, load_cell, publish, require,
)
from .pilot_protocol import digest, file_sha256

_DISK_MIN_BYTES = 8 * 1024**3
_CUDA_MIN_BYTES = 2 * 1024**3
_SEAL_RESERVE_SECONDS = 60.0


def _resources(directory: Path, device: torch.device):
    disk_free = shutil.disk_usage(directory).free
    require(disk_free >= _DISK_MIN_BYTES, 'PA2 requires at least 8 GiB free in the run volume')
    if device.type == 'cuda':
        cuda_free = torch.cuda.mem_get_info(device)[0]
        require(cuda_free >= _CUDA_MIN_BYTES, 'PA2 requires at least 2 GiB free on the training GPU')
        return {'disk_free_bytes': disk_free, 'cuda_free_bytes': cuda_free}
    return {'disk_free_bytes': disk_free, 'cuda_free_bytes': None}


def _build(train_tsv, pilot_directory, timing_directory, device):
    runtime = runtime_binding(device)
    prior = pilot_binding(Path(pilot_directory), Path(timing_directory), device)
    data = fitting_data(Path(train_tsv))
    plan = build_plan(data, runtime, prior)
    validate_plan_identity(plan)
    return plan, data


def _load_plan(directory):
    plan = runner.read_json(directory / 'plan.json')
    validate_plan_identity(plan)
    return plan


def _publish_status(directory, plan, status, *, completed=0, current=None, budget=None, reason=None, seal=None):
    state = {'kind': plan['kind'], 'status': status, 'plan_id': plan['plan_id'], 'regularizer': REGULARIZER,
             'n_completed_cells': completed, 'n_expected_cells': len(plan['cells']), 'current_cell': current,
             'active_seconds': budget.used() if budget is not None else 0., 'reason': reason,
             'seal_id': seal['seal_id'] if seal is not None else None,
             'exposure_passed': seal['result']['exposure_passed'] if seal is not None else None,
             'external_evaluation': 'not run; separate authorization required'}
    runner.atomic_json(directory / 'status.json', state)
    return state


def prepare_run(train_tsv, pilot_directory, timing_directory, directory: Path, device):
    directory = Path(directory)
    with runner.single_writer(directory):
        require(not any(p.name != '.writer.lock' for p in directory.iterdir()), 'refusing to overwrite a formal run')
        resources = _resources(directory, device)
        plan, _ = _build(train_tsv, pilot_directory, timing_directory, device)
        runner.atomic_json(directory / 'plan.json', plan)
        publish(directory / 'preflight.json', {'plan_id': plan['plan_id'], **resources})
        _publish_status(directory, plan, 'prepared')
        return plan


def _train_cell(directory, cell, plan, data, device, stop, budget, index):
    path = cell_directory(directory, cell)
    if (path / 'certificate.json').is_file():
        return known_certificate(path, cell)
    checkpoint, audit_path = path / 'resume.pt', path / 'audit.json'
    job = FormalJob(cell['seed'], cell['qk_mode'], cell['mapping'])
    record = load_cell(path, cell, plan, job=job, vocab_size=data.vocab_size, complete=False) if checkpoint.exists() else None
    if record is None or not record['complete']:
        require(not audit_path.exists(), 'audit appeared before complete training')
        del record
        message = lambda text, **opts: print(f'[{index}/{len(plan["cells"])} seed={cell["seed"]}] {text}', **opts)
        outcome = runner.train(job, data, path, cell['identity'], device, stop=stop, deadline=budget.deadline,
                               checkpoint_every=plan['checkpoint_every'], emit=message, on_checkpoint=budget.commit)
        if outcome == 'paused':
            return None
        require(outcome == 'complete', f'unexpected training state: {outcome!r}')
        record = load_cell(path, cell, plan, job=job, vocab_size=data.vocab_size, complete=True)
    else:
        require(record['epoch'] == plan['recipe']['epochs'], 'completed record violates epoch budget')
    sha = file_sha256(checkpoint)
    if audit_path.exists():
        audit = existing_audit(path, cell, sha)
    else:
        reserve = plan['pilot']['audit_reserve_seconds'][cell['arm']]
        if stop.requested or budget.remaining() <= reserve:
            return None
        budget.commit()
        audit = audit_best(job, data, record, device)
        budget.commit()
    require(file_sha256(checkpoint) == sha, 'completed checkpoint changed during internal audit')
    return certify_cell(path, cell, record, audit, sha)


def train_run(train_tsv, pilot_directory, timing_directory, directory: Path, device, *, approve_plan: str,
              resume: bool = False, stop=None, session_seconds=None):
    directory = Path(directory)
    start, wall = time.monotonic(), time.time()
    require((directory / 'plan.json').is_file(), 'prepare a PA2 plan before training')
    require(session_seconds is None or finite_nonnegative(session_seconds) and session_seconds > 0.,
            'session time cap must be positive and finite')
    with runner.single_writer(directory):
        plan = _load_plan(directory)
        require(plan['plan_id'] == approve_plan, 'training approval must be the exact prepared PA2 plan id')
        require(binding(directory / 'preflight.json')['plan_id'] == approve_plan, 'preflight belongs to another plan')
        state = runner.read_json(directory / 'status.json')
        require(state.get('kind') == plan['kind'] and state.get('plan_id') == approve_plan, 'wrong PA2 status')
        if state.get('status') == 'sealed':
            require(verify_seal(directory, plan)['seal_id'] == state['seal_id'], 'sealed status disagrees with integrity check')
            return state
        if state.get('status') == 'budget_exhausted':
            return state
        budget_exists = (directory / 'budget.json').exists()
        require(resume == budget_exists, 'use --resume only for an already initialized training budget')
        if not resume:
            require(state['status'] == 'prepared' and not (directory / 'cells').exists(), 'new training may not reuse existing cells')
        _resources(directory, device)
        fresh_plan, data = _build(train_tsv, pilot_directory, timing_directory, device)
        require(fresh_plan == plan, 'PA2 environment, inputs, authorization or prescribed training plan changed')
        budget = ActiveBudget(directory, plan, started=start, wall_started=wall, fresh=not resume, session_seconds=session_seconds)
        stop = runner.DirectoryStop(stop if stop is not None else runner.Stop(), directory, resume=resume)
        certs, observations = [], []
        current = None
        try:
            seal_path = directory / 'training_seal.json'
            if seal_path.is_file():
                seal = verify_seal(directory, plan)
                return _publish_status(directory, plan, 'sealed', completed=len(plan['cells']), budget=budget, seal=seal)
            for index, cell in enumerate(plan['cells'], 1):
                current = {k: cell[k] for k in ('seed', 'arm')}
                if stop.requested or budget.remaining() <= 0.:
                    status = 'paused' if stop.requested else budget.stop_status()
                    return _publish_status(directory, plan, status, completed=len(certs), current=current, budget=budget,
                                           reason='pause requested' if stop.requested else 'time cap')
                _publish_status(directory, plan, 'running', completed=len(certs), current=current, budget=budget)
                result = _train_cell(directory, cell, plan, data, device, stop, budget, index)
                if result is None:
                    reserve = plan['pilot']['audit_reserve_seconds'][cell['arm']]
                    status = 'paused' if stop.requested else budget.stop_status(reserve=reserve)
                    return _publish_status(directory, plan, status, completed=len(certs), current=current, budget=budget,
                                           reason='pause requested' if stop.requested else 'time cap or internal audit reservation')
                certificate, counts = result
                certs.append(certificate)
                observations.append({k: certificate[k] for k in ('seed', 'qk_mode', 'mapping', 'params', 'completed_steps')}
                                    | {'audit': counts})
                budget.commit()
                print(f'PA2 certified {len(certs)}/{len(plan["cells"])}: seed={cell["seed"]} {cell["arm"]}', flush=True)
            current = None
            require(runtime_binding(device) == plan['runtime'], 'runtime changed during formal training')
            result = summarize_audits(observations, plan)
            if budget.remaining() <= _SEAL_RESERVE_SECONDS:
                return _publish_status(directory, plan, budget.stop_status(reserve=_SEAL_RESERVE_SECONDS),
                                       completed=len(certs), budget=budget, reason='time cap before sealing training')
            body = {'plan_id': plan['plan_id'], 'certificates': certs, 'result': result}
            seal = {**body, 'seal_id': digest(body)}
            runner.atomic_json(seal_path, seal)
            verified = verify_seal(directory, plan)
            require(verified == seal, 'independent seal verification disagrees')
            return _publish_status(directory, plan, 'sealed', completed=len(certs), budget=budget, seal=seal)
        except Exception as exc:
            _publish_status(directory, plan, 'interrupted', completed=len(certs), current=current, budget=budget,
                            reason=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            budget.commit(close=True)


def status_of(directory: Path):
    plan = _load_plan(directory)
    status = runner.read_json(directory / 'status.json')
    require(status['plan_id'] == plan['plan_id'] and status['kind'] == plan['kind'], 'status identity changed')
    path = directory / 'budget.json'
    if path.exists():
        budget = binding(path)
        require(budget['plan_id'] == plan['plan_id'], 'budget identity changed')
        status['last_committed_active_seconds'] = budget['charged_seconds']
    return status


def verify_run(directory: Path):
    plan = _load_plan(directory)
    repo = Path(__file__).resolve().parents[2]
    for group in ('source_sha256', 'environment_sha256'):
        for relative, checksum in plan['runtime'][group].items():
            path = (repo / relative).resolve()
            require(path.is_relative_to(repo) and file_sha256(path) == checksum, f'frozen file changed: {relative}')
    status = status_of(directory)
    require(status['status'] == 'sealed', 'only a fully sealed internal training run can be verified')
    verified = verify_seal(directory, plan)
    require(verified['seal_id'] == status['seal_id'], 'status does not match final seal')
    return {'plan_id': plan['plan_id'], 'seal_id': verified['seal_id'], 'n_cells': len(verified['certificates']),
            'exposure_passed': verified['result']['exposure_passed'], 'n_failures': len(verified['result']['failures'])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'train', 'pause', 'status', 'verify'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--directory', required=True, type=Path)
        if name in ('prepare', 'train'):
            cmd.add_argument('--train-tsv', required=True, type=Path)
            cmd.add_argument('--pilot-directory', required=True, type=Path)
            cmd.add_argument('--timing-directory', required=True, type=Path)
            cmd.add_argument('--device', choices=('cuda:0',), default='cuda:0')
        if name == 'train':
            cmd.add_argument('--approve-plan', required=True)
            cmd.add_argument('--resume', action='store_true')
            cmd.add_argument('--session-minutes', type=float)
    args = parser.parse_args(argv)
    if args.command == 'status':
        print(json.dumps(status_of(args.directory), ensure_ascii=False, indent=2, sort_keys=True))
    elif args.command == 'pause':
        require(status_of(args.directory)['status'] in {'running', 'paused', 'interrupted'}, 'no live or resumable PA2 training to pause')
        runner.request_pause(args.directory)
        print('PA2 pause requested')
    elif args.command == 'verify':
        print(json.dumps(verify_run(args.directory), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        device = runner.configure_device(args.device)
        common = (args.train_tsv, args.pilot_directory, args.timing_directory, args.directory, device)
        if args.command == 'prepare':
            plan = prepare_run(*common)
            print(f"PA2 prepared: {plan['plan_id']} ({len(plan['cells'])} cells, lambda={REGULARIZER:.2f})", flush=True)
        else:
            cap = None if args.session_minutes is None else args.session_minutes * 60.
            with runner.stop_signals() as stop:
                result = train_run(*common, approve_plan=args.approve_plan, resume=args.resume, stop=stop, session_seconds=cap)
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
