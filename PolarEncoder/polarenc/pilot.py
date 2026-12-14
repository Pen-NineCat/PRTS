"""PE1: budgeted smoke and all-or-nothing rehearsal of each paired regularizer tier."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

from .audit import audit_model, exposure_checks
from .data import prepare
from .runner import (DirectoryStop, Job, atomic_json, best_model, configure_device, device_record,
                     read_checkpoint, read_json, request_pause, single_writer, stop_signals, train)

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
SOURCE = 'https://dl.fbaipublicfiles.com/glue/data/SST-2.zip'
SOURCE_SHA256 = 'd67e16fb55739c1b32cdce9877596db1c127dc322d93c082281f64057c16deaa'
TRAIN_SHA256 = '48eac26399f8456935f81dd9e3a745c1430adb6c62e233ccfe22db4a0d15d1d1'
SEEDS = (100, 101)
ARMS = ('binary', 'magnitude', 'signed')
GRID = (.01, .05, .20)
EPOCHS = 4
BUDGET = 8 * 3600.
MARGIN = 1.30
TRACK_FILES = ['pyproject.toml', 'uv.lock', '.python-version',
               'PolarEncoder/Docs/Plans/PE0-2_嵌入极性实验方案.md',
               *('PolarEncoder/polarenc/' + name for name in ('__init__.py', 'model.py', 'data.py', 'runner.py', 'audit.py', 'pilot.py'))]


def digest_object(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def file_hashes(names=TRACK_FILES):
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}


def recorded_environment(device):
    result = device_record(device)
    if device.type == 'cuda':
        # Driver is metadata only. Do not invoke audit/evaluation in a separate process.
        call = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=10, check=True)
        result['driver_versions'] = call.stdout.strip().splitlines()
    return result


def freeze(path, value):
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f'{path.name} differs; refuse to resume with changed source, data, environment or cells')
    else:
        atomic_json(path, value)
    return digest_object(value)


def cell_config(job):
    return (f'fr{round(job.regularizer * 100):02d}/seed-{job.seed:02d}'
            f'/{job.embed}-{job.deep}')


class StageClock:
    def __init__(self, directory):
        self.path = directory/'clock.json'
        self.base = read_json(self.path)['active_seconds'] if self.path.exists() else 0.
        self.since = time.monotonic()

    @property
    def active(self):
        return self.base + time.monotonic() - self.since

    def flush(self):
        atomic_json(self.path, {'active_seconds': self.active})

    def deadline(self, remaining_seconds, minutes=None):
        allowed = remaining_seconds - self.base
        if minutes is not None:
            allowed = min(allowed, minutes * 60.)
        return self.since + max(0., allowed)


def cell(job, data, parent, digest, device, stop, deadline, clock):
    name = cell_config(job)
    path = parent/name
    identity = digest_object({'plan': digest, 'cell': asdict(job)})
    saved_audit = path/'audit.json'
    if saved_audit.exists():
        info = read_json(saved_audit)
        if info['identity'] != identity:
            raise RuntimeError(f'Audit identity mismatch: {name}')
        return info['audit']
    if stop.requested or time.monotonic() >= deadline:
        return None
    print(f'{name}: start or resume', flush=True)
    outcome = train(job, data, path, identity, device, stop=stop, deadline=deadline, on_checkpoint=clock.flush)
    if outcome != 'complete' or stop.requested or time.monotonic() >= deadline:
        return None
    snapshot = read_checkpoint(path, identity, complete=True)
    model = best_model(job, data, snapshot, device)
    audit = audit_model(model, data.valid, job.batch_size, device, lambda: stop.requested or time.monotonic() >= deadline)
    if audit is None:
        return None
    if (audit['correct'], audit['n']) != (snapshot['best']['correct'], snapshot['best']['n']):
        raise AssertionError(f'Selected checkpoint does not reproduce validation count: {name}')
    audit.update({key: snapshot[key] for key in ('params', 'calibration', 'history', 'active_seconds',
                                                'peak_alloc_bytes', 'peak_reserved_bytes', 'completed_steps')},
                 best_epoch=snapshot['best']['epoch'])
    atomic_json(saved_audit, {'identity': identity, 'audit': audit})
    clock.flush()
    return audit


def manifest_base(data, device, stage):
    return {'version': 1, 'stage': stage, 'files': file_hashes(), 'environment': recorded_environment(device),
            'source': {'archive': SOURCE, 'archive_sha256': SOURCE_SHA256,
                       'member': 'SST-2/train.tsv', 'train_sha256': TRAIN_SHA256},
            'data_fingerprint': data.fingerprint, 'data': data.metadata,
            'train_order': 'torch CPU randperm(seed * 1000003 + zero-based epoch); fixed sample-ID ascending base',
            'holdout': 'Not accessible to this module; PE1 only consumes official train.tsv.'}


def run(args, stop):
    directory = args.directory.resolve()
    with single_writer(directory):
        clock = StageClock(directory)
        try:
            return run_locked(args, DirectoryStop(stop, directory, resume=args.resume), clock, directory)
        finally:
            clock.flush()


def run_locked(args, stop, clock, directory):
    device = configure_device(args.device)
    plan_path, summary_path = directory/'plan.json', directory/'summary.json'
    data = prepare(args.train, stage='pilot')
    base = manifest_base(data, device, args.command)
    if args.command == 'smoke':
        jobs = [Job(seed=SEEDS[0], regularizer=GRID[0], embed=arm, epochs=1) for arm in ARMS]
        base.update(arms=list(ARMS), budget_seconds=BUDGET, cells=[asdict(x) for x in jobs],
                    purpose='Timing only; audit numbers from this one epoch cannot admit or select an arm.')
        identity = freeze(plan_path, base)
        if summary_path.exists() and read_json(summary_path)['status'] == 'smoke_complete':
            return read_json(summary_path)
        deadline = clock.deadline(BUDGET, args.minutes)
        runs = []
        for job in jobs:
            result = cell(job, data, directory, identity, device, stop, deadline, clock)
            if result is None:
                return publish(summary_path, 'paused', clock, audits_completed=len(runs), cells=len(jobs))
            runs.append(result)
        sec = clock.active
        # Each smoke arm includes calibration, training, validation, audit and serialization.
        projected = sec + sec * EPOCHS * len(SEEDS) * len(GRID) * MARGIN
        return publish(summary_path, 'smoke_complete', clock, plan_digest=identity,
                       data_fingerprint=data.fingerprint, projected_total_seconds=projected, budget_seconds=BUDGET,
                       have_budget=projected <= BUDGET,
                       cells=[dict(arm=job.embed, steps=row['completed_steps'], active_seconds=row['active_seconds'],
                                   peak_alloc_bytes=row['peak_alloc_bytes']) for job, row in zip(jobs, runs)])

    smoke = read_json(args.smoke/'summary.json')
    smoke_plan = read_json(args.smoke/'plan.json')
    if smoke.get('status') != 'smoke_complete' or smoke.get('plan_digest') != digest_object(smoke_plan):
        raise RuntimeError('Complete a valid three-arm smoke run before freezing pilot')
    for key in ('files', 'environment', 'data_fingerprint', 'source'):
        if smoke_plan[key] != base[key]:
            raise RuntimeError(f'Smoke/pilot mismatch for {key}')
    if not smoke.get('have_budget') or smoke['projected_total_seconds'] > BUDGET:
        raise RuntimeError('Projected complete pilot exceeds 8 GPU hours; stop before freeze')
    tiers = [[Job(seed=seed, regularizer=reg, embed=arm, epochs=EPOCHS) for seed in SEEDS for arm in ARMS]
             for reg in GRID]
    base.update(arms=list(ARMS), seeds=list(SEEDS), grid=list(GRID), budget_seconds=BUDGET,
                smoke_plan_digest=smoke['plan_digest'], smoke_seconds=smoke['active_seconds'],
                cells=[[asdict(j) for j in tier] for tier in tiers], criteria={
                    'target': .20, 'tolerance': .03, 'pair_gap': .03, 'min_tail': .005,
                    'active_negative_fraction': [.10, .90], 'min_baseline_over_majority_pp': 5.,
                    'choose': 'First tier with both seeds and all arms passing; never compare scores to choose the tier.'})
    identity = freeze(plan_path, base)
    if summary_path.exists() and read_json(summary_path)['status'] in ('gate_passed', 'gate_failed'):
        return read_json(summary_path)
    majority = int(data.valid.labels.bincount(minlength=2).max())
    deadline = clock.deadline(BUDGET - smoke['active_seconds'], args.minutes)
    decisions = []
    for reg, jobs in zip(GRID, tiers):
        tallies = {seed: {} for seed in SEEDS}
        for job in jobs:
            result = cell(job, data, directory, identity, device, stop, deadline, clock)
            if result is None:
                status = 'paused' if clock.active + smoke['active_seconds'] < BUDGET else 'budget_exhausted'
                return publish(summary_path, status, clock, plan_digest=identity, decisions=decisions,
                               current_lambda=reg, complete_in_tier=sum(map(len, tallies.values())),
                               smoke_seconds=smoke['active_seconds'])
            tallies[job.seed][job.embed] = result
        issues = {str(seed): exposure_checks(tallies[seed], baseline='binary', majority_correct=majority)
                  for seed in SEEDS}
        decisions.append({'lambda': reg, 'seeds': issues,
                          'correct_counts': {str(seed): {arm: result['correct'] for arm, result in rows.items()}
                                             for seed, rows in tallies.items()}})
        if not any(issues.values()):
            return publish(summary_path, 'gate_passed', clock, selected_lambda=reg, decisions=decisions,
                           plan_digest=identity, validation_n=len(data.valid.labels), majority_correct=majority,
                           smoke_seconds=smoke['active_seconds'])
    return publish(summary_path, 'gate_failed', clock, decisions=decisions, plan_digest=identity,
                   validation_n=len(data.valid.labels), majority_correct=majority, smoke_seconds=smoke['active_seconds'])


def publish(path, status, clock, **details):
    value = dict(status=status, active_seconds=clock.active, **details)
    atomic_json(path, value)
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('smoke', 'pilot'):
        p = sub.add_parser(command)
        p.add_argument('--train', type=Path, default=PROJECT/'data/SST-2/train.tsv')
        p.add_argument('--directory', type=Path, default=PROJECT/f'results/pe1-{command}-v1')
        p.add_argument('--device', default='cuda')
        p.add_argument('--minutes', type=float, help='Pause after a finite wall-time slice, not a training hyperparameter')
        p.add_argument('--resume', action='store_true', help='Clear an explicit pause request')
        if command == 'pilot':
            p.add_argument('--smoke', type=Path, default=PROJECT/'results/pe1-smoke-v1')
    for cmd in ('status', 'pause'):
        p = sub.add_parser(cmd)
        p.add_argument('directory', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'status':
        path = args.directory
        value = read_json(path/'summary.json') if (path/'summary.json').is_file() else {'status': 'no_stage_summary_yet'}
        clock = path/'clock.json'
        if clock.is_file():
            value['latest_recorded_active_seconds'] = read_json(clock)['active_seconds']
        value['pause_requested'] = (path/'pause.request').is_file()
    elif args.command == 'pause':
        request_pause(args.directory)
        value = {'status': 'pause_requested', 'directory': str(args.directory)}
    else:
        if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
            parser.error('--minutes must be a positive finite value')
        with stop_signals() as stop:
            value = run(args, stop)
    print(json.dumps(value, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
