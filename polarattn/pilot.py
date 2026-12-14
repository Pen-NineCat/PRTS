"""PA1 only: time and run the internal SST-2 pilot. No benchmark loader or PA2 entry."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch
from polarenc import runner

from .auditing import audit_best
from .fixtures import ARMS, arm_id
from .pilot_gate import evaluate_dose
from .pilot_protocol import (
    CHECKPOINT_EVERY, DOSES, FORMAL_SECONDS, PILOT_SECONDS, SEEDS, TIMING_SECONDS, VERSION,
    PilotJob, data_binding, digest, file_sha256, fitting_data, initialization_binding, runtime_binding,
)
from .pilot_timing import profile


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _new_directory(directory: Path):
    _require(not any(p.name != '.writer.lock' for p in directory.iterdir()),
             'Choose a fresh PA1 run directory; existing runs are not overwritten')


def _finite_seconds(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _timing_eligible(probe: dict, elapsed: float) -> bool:
    estimate = probe.get('estimate')
    return (probe['status'] == 'complete' and _finite_seconds(elapsed) and elapsed <= TIMING_SECONDS
            and isinstance(estimate, dict) and _finite_seconds(estimate.get('pilot_estimated_seconds'))
            and 0 < estimate['pilot_estimated_seconds'] <= PILOT_SECONDS)


def run_timing(train_tsv: Path, directory: Path, device: torch.device, *, stop=None) -> dict:
    directory = Path(directory)
    started = time.monotonic()
    with runner.single_writer(directory):
        _new_directory(directory)
        sources = runtime_binding(device)
        data = fitting_data(train_tsv)
        fit = data_binding(data)
        preparation_seconds = time.monotonic() - started
        probe = profile(data, device, scratch=directory / 'scratch', stop=stop,
                        deadline=started + TIMING_SECONDS, preparation_seconds=preparation_seconds)
        _require(runtime_binding(device) == sources, 'Source, environment or device changed during timing')
        elapsed = time.monotonic() - started
        eligible = _timing_eligible(probe, elapsed)
        payload = {'kind': VERSION + ':timing', 'runtime': sources, 'fit': fit,
                   'limits_seconds': {'timing': TIMING_SECONDS, 'pilot': PILOT_SECONDS, 'formal_forecast': FORMAL_SECONDS},
                   'elapsed_seconds': elapsed, 'pilot_eligible': eligible, 'profile': probe}
        envelope = {**payload, 'timing_id': digest(payload)}
        runner.atomic_json(directory / 'timing.json', envelope)
    return envelope


def _read_timing(directory: Path, runtime: dict, fit: dict) -> dict:
    report = runner.read_json(directory / 'timing.json')
    timing_id = report.pop('timing_id', None)
    _require(timing_id == digest(report) and report['kind'] == VERSION + ':timing', 'Invalid PA1 timing record')
    _require(report['runtime'] == runtime and report['fit'] == fit, 'PA1 timing inputs or environment changed')
    _require(report['pilot_eligible'] is True and _timing_eligible(report['profile'], report['elapsed_seconds']),
             'Do not start PA1: timing did not finish inside its cap or full pilot forecast exceeds the cap')
    return {**report, 'timing_id': timing_id}


def _make_plan(data, runtime: dict, fit: dict, timing: dict) -> dict:
    initial = initialization_binding(data.vocab_size)
    template = PilotJob(SEEDS[0], *ARMS[0], DOSES[0])
    expected_steps = template.epochs * math.ceil(len(data.train.ids) / template.batch_size)
    orders = {str(seed): [digest(data.train.ids[runner.order_for_epoch(len(data.train.ids), seed, e)].tolist())
                          for e in range(template.epochs)] for seed in SEEDS}
    cells = [{'seed': seed, 'qk_mode': mode, 'mapping': mapping, 'arm': arm_id(mode, mapping),
              'regularizer': dose} for dose in DOSES for seed in SEEDS for mode, mapping in ARMS]
    recipe = {k: v for k, v in asdict(template).items() if k not in {'seed', 'qk_mode', 'mapping', 'regularizer'}}
    estimate = timing['profile']['estimate']
    audit_reserve = {}
    for mode, mapping in ARMS:
        arm = arm_id(mode, mapping)
        seconds = estimate['arm_seconds'][arm]['audit_seconds']
        _require(_finite_seconds(seconds) and seconds > 0, 'Invalid timing reservation for audit pass')
        audit_reserve[arm] = max(5.0, float(seconds))
    payload = {'kind': VERSION + ':pilot', 'runtime': runtime, 'fit': fit, 'initialization': initial,
               'timing_id': timing['timing_id'], 'expected_steps': expected_steps, 'orders_sha256': orders,
               'checkpoint_every': CHECKPOINT_EVERY, 'recipe': recipe,
               'doses': list(DOSES), 'seeds': list(SEEDS), 'valid_n': len(data.valid.ids),
               'majority_correct': max(fit['tensors']['valid']['class_counts']),
               'active_budget_seconds': PILOT_SECONDS, 'audit_reserve_seconds': audit_reserve, 'cells': cells}
    plan_id = digest(payload)
    return {**payload, 'plan_id': plan_id,
            'cells': [{**cell, 'identity': digest({'plan_id': plan_id, **cell})} for cell in cells]}


def _dose_name(dose):
    return f'lambda-{DOSES.index(dose) + 1:02d}'


def _cell_path(directory: Path, cell: dict) -> Path:
    return directory / _dose_name(cell['regularizer']) / str(cell['seed']) / cell['arm']


class _Budget:
    """Charge elapsed invocation time, including preparation, validation and audit.

    While live, checkpoint the elapsed charge and wall-clock anchor.  On a hard
    stop, conservatively also charge elapsed wall time between the last persisted
    anchor and recovery (which can include downtime).  An invalid or backward
    clock on crash recovery fails closed instead of refreshing the budget.
    """

    def __init__(self, directory: Path, plan: dict, started: float, wall_started: float, *, resume: bool):
        self.path = directory / 'budget.json'
        self.plan_id, self.limit = plan['plan_id'], plan['active_budget_seconds']
        self.started = started
        self.prior_seconds = 0.0
        if self.path.exists():
            previous = runner.read_json(self.path)
            checksum = previous.pop('sha256', None)
            _require(resume and checksum == digest(previous) and previous['plan_id'] == self.plan_id
                     and _finite_seconds(previous['charged_seconds']) and previous['limit_seconds'] == self.limit,
                     'PA1 budget ledger does not match the frozen run')
            self.prior_seconds = previous['charged_seconds']
            anchor = previous['active_wall_anchor']
            if anchor is not None:
                _require(_finite_seconds(anchor) and anchor <= wall_started, 'Cannot safely account for hard-stop elapsed time')
                self.prior_seconds += wall_started - anchor
        elif resume:
            # A missing ledger is not permission to run a second allowance.
            raise ValueError('Missing PA1 budget ledger')
        self.deadline = self.started + max(0.0, self.limit - self.prior_seconds)
        self.write()

    def used(self):
        return self.prior_seconds + time.monotonic() - self.started

    def remaining(self):
        return self.limit - self.used()

    def write(self, *, close=False):
        payload = {'plan_id': self.plan_id, 'limit_seconds': self.limit, 'charged_seconds': self.used(),
                   'active_wall_anchor': None if close else time.time()}
        runner.atomic_json(self.path, {**payload, 'sha256': digest(payload)})


def _state(directory: Path, plan: dict, budget: _Budget, *, status: str, counts: list,
           dose=None, cell=None, selected=None, reason=None) -> dict:
    payload = {'kind': plan['kind'], 'plan_id': plan['plan_id'], 'status': status, 'current_dose': dose,
               'current_cell': cell, 'selected_regularizer': selected, 'reason': reason,
               'completed_doses': counts, 'active_seconds': budget.used()}
    runner.atomic_json(directory / 'status.json', payload)
    return payload


def _load_cell(directory, cell, plan, *, need_complete=True):
    record = runner.read_checkpoint(directory, cell['identity'], complete=need_complete)
    if not need_complete:
        return record
    epochs = plan['recipe']['epochs']
    history = record['history']
    expected_counts = math.ceil(plan['expected_steps'] / epochs)
    _require(record['completed_steps'] == plan['expected_steps'] and record['epoch'] == epochs
             and record['next_batch'] == 0 and len(history) == epochs
             and all(row['epoch'] == i + 1 and row['valid']['n'] == plan['valid_n']
                     and row['train_steps'] == expected_counts and 0 <= row['valid']['correct'] <= plan['valid_n']
                     and _finite_seconds(row['valid']['nll']) for i, row in enumerate(history)),
             f'Incomplete training step or validation ledger: {directory}')
    best = record['best']
    expected = max(history, key=lambda item: item['valid']['correct'])
    _require(best['epoch'] == expected['epoch']
             and all(best[k] == expected['valid'][k] for k in ('correct', 'n', 'nll')),
             f'Best checkpoint violates earliest-highest selection: {directory}')
    param_n = plan['initialization']['discrete_parameters']
    expected_param_n = param_n - (2 * plan['recipe']['steps'] * plan['recipe']['heads']
                                  if cell['qk_mode'] == 'continuous' else 0)
    _require(record['params'] == expected_param_n, f'Parameter count disagrees with frozen template: {directory}')
    return record


def _cell_result(directory: Path, cell: dict, plan: dict, data, device, stop, budget: _Budget):
    file = directory / 'resume.pt'
    audit_file = directory / 'audit.json'
    job = PilotJob(cell['seed'], cell['qk_mode'], cell['mapping'], cell['regularizer'])
    if not file.exists() or not _load_cell(directory, cell, plan, need_complete=False)['complete']:
        _require(not audit_file.exists(), f'Audit exists without complete checkpoint: {directory}')
        status = runner.train(job, data, directory, cell['identity'], device, stop=stop,
                              deadline=budget.deadline, checkpoint_every=CHECKPOINT_EVERY, on_checkpoint=budget.write)
        if status == 'paused':
            return None
        _require(status == 'complete', f'Unrecognized training status: {status!r}')
    record = _load_cell(directory, cell, plan)
    checkpoint_sha = file_sha256(file)
    expected = {**cell, 'checkpoint_sha256': checkpoint_sha, 'params': record['params'],
                'completed_steps': record['completed_steps']}
    if audit_file.exists():
        existing = runner.read_json(audit_file)
        sha = existing.pop('sha256', None)
        _require(sha == digest(existing) and {k: v for k, v in existing.items() if k != 'audit'} == expected,
                 f'Audit does not match training checkpoint: {audit_file}')
        audit = existing['audit']
    else:
        if stop.requested or budget.remaining() < plan['audit_reserve_seconds'][cell['arm']]:
            return None
        budget.write()
        audit = audit_best(job, data, record, device)
        budget.write()
        out = {**expected, 'audit': audit}
        runner.atomic_json(audit_file, {**out, 'sha256': digest(out)})
    selected = record['best']
    _require((audit['n'], audit['correct'], audit['best_epoch']) == (selected['n'], selected['correct'], selected['epoch']),
             f'Audit no longer describes the selected model: {directory}')
    return {**expected, 'audit_sha256': file_sha256(audit_file), 'audit': audit}


def run_pilot(train_tsv: Path, timing_directory: Path, directory: Path, device: torch.device, *,
              resume: bool = False, stop=None) -> dict:
    directory = Path(directory)
    started, wall_started = time.monotonic(), time.time()
    with runner.single_writer(directory):
        plan_file = directory / 'plan.json'
        if resume:
            _require(plan_file.is_file(), 'Resume requires an existing PA1 pilot plan')
        else:
            _new_directory(directory)
        runtime = runtime_binding(device)
        data = fitting_data(train_tsv)
        fit = data_binding(data)
        timing = _read_timing(Path(timing_directory), runtime, fit)
        plan = _make_plan(data, runtime, fit, timing)
        if resume:
            _require(runner.read_json(plan_file) == plan, 'PA1 resume binding changed')
            latest_file = directory / 'status.json'
            if latest_file.is_file():
                latest = runner.read_json(latest_file)
                _require(latest.get('plan_id') == plan['plan_id'], 'PA1 status belongs to another run')
                if latest.get('status') in {'selected', 'not_admitted', 'budget_exhausted'}:
                    return latest
        else:
            runner.atomic_json(plan_file, plan)
        budget = _Budget(directory, plan, started, wall_started, resume=resume)
        stop = runner.DirectoryStop(stop if stop is not None else runner.Stop(), directory, resume=resume)
        counts = []
        try:
            for dose in DOSES:
                observations = []
                for cell in (item for item in plan['cells'] if item['regularizer'] == dose):
                    arm = cell['arm']
                    visible = {'seed': cell['seed'], 'arm': arm}
                    if stop.requested or budget.remaining() <= 0:
                        status = 'paused' if stop.requested else 'budget_exhausted'
                        return _state(directory, plan, budget, status=status, dose=dose, cell=visible, counts=counts,
                                      reason='pause requested' if stop.requested else 'active time cap')
                    _state(directory, plan, budget, status='running', dose=dose, cell=visible, counts=counts)
                    out = _cell_result(_cell_path(directory, cell), cell, plan, data, device, stop, budget)
                    if out is None:
                        status = 'paused' if stop.requested else 'budget_exhausted'
                        return _state(directory, plan, budget, status=status, dose=dose, cell=visible, counts=counts,
                                      reason='pause requested' if stop.requested else 'active cap or audit reservation')
                    observations.append(out)
                gate_fields = ('seed', 'qk_mode', 'mapping', 'params', 'completed_steps', 'audit')
                gate_inputs = [{key: row[key] for key in gate_fields} for row in observations]
                result = evaluate_dose(gate_inputs, steps=plan['recipe']['steps'], heads=plan['recipe']['heads'],
                                       width=plan['recipe']['width'], expected_steps=plan['expected_steps'],
                                       discrete_parameters=plan['initialization']['discrete_parameters'],
                                       valid_n=plan['valid_n'], majority_correct=plan['majority_correct'])
                expected = {'plan_id': plan['plan_id'], 'regularizer': dose,
                            'checkpoint_and_audit': [{k: r[k] for k in ('seed', 'arm', 'identity', 'checkpoint_sha256', 'audit_sha256')}
                                                     for r in observations],
                            'result': result}
                report_path = directory / _dose_name(dose) / 'gate.json'
                published = {**expected, 'sha256': digest(expected)}
                if report_path.exists():
                    _require(runner.read_json(report_path) == published, 'Frozen dose report no longer matches its inputs')
                else:
                    runner.atomic_json(report_path, published)
                counts.append({'regularizer': dose, 'cells': len(observations), 'passed': result['passed'],
                               'n_failures': len(result['failures']), 'gate_sha256': file_sha256(report_path)})
                budget.write()
                print(f'PA1 lambda={dose:.2f}: {"passed" if result["passed"] else "failed"} ({len(result["failures"])} checks)', flush=True)
                if budget.remaining() <= 0:
                    return _state(directory, plan, budget, status='budget_exhausted', dose=dose, counts=counts,
                                  reason='active time cap before admitting a complete dose')
                if result['passed']:
                    return _state(directory, plan, budget, status='selected', dose=dose, counts=counts, selected=dose)
            return _state(directory, plan, budget, status='not_admitted', counts=counts,
                          reason='no common rate regularizer passed all gates')
        finally:
            budget.write(close=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('time', 'pilot', 'pause', 'status'):
        command = commands.add_parser(name)
        command.add_argument('--directory', type=Path, required=True)
        if name in ('time', 'pilot'):
            command.add_argument('--train-tsv', type=Path, required=True)
            command.add_argument('--device', choices=('cuda:0',), default='cuda:0')
        if name == 'pilot':
            command.add_argument('--timing-directory', type=Path, required=True)
            command.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.command in ('pause', 'status'):
        plan = runner.read_json(args.directory / 'plan.json')
        _require(plan.get('kind') == VERSION + ':pilot', 'Expected an existing PA1 pilot plan')
        if args.command == 'pause':
            runner.request_pause(args.directory)
            print('PA1 pause requested')
        else:
            state = runner.read_json(args.directory / 'status.json')
            _require(state.get('plan_id') == plan['plan_id'], 'Status does not match this pilot')
            print(json.dumps(state, sort_keys=True, ensure_ascii=False, indent=2))
        return 0
    device = runner.configure_device(args.device)
    with runner.stop_signals() as stop:
        if args.command == 'time':
            result = run_timing(args.train_tsv, args.directory, device, stop=stop)
            print(f'PA1 timing: {result["profile"]["status"]}, pilot eligible={result["pilot_eligible"]}')
        else:
            result = run_pilot(args.train_tsv, args.timing_directory, args.directory, device,
                               resume=args.resume, stop=stop)
            print(f'PA1 pilot: {result["status"]}, selected lambda={result["selected_regularizer"]}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
