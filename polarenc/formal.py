"""Freeze and run PE2, with optional jointly registered PE3. This module never reads the holdout."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

from .audit import exposure_checks
from .data import prepare
from .pilot import (ARMS, EPOCHS, GRID, PROJECT, SEEDS, TRACK_FILES, StageClock, cell, cell_config,
                    digest_object, file_hashes, freeze, manifest_base, publish)
from .replay import replay_model
from .runner import (DirectoryStop, Job, atomic_json, best_model, configure_device, read_checkpoint,
                     read_json, single_writer, stop_signals)

POSITION_ARMS = (('binary', 'binary'), ('signed', 'binary'), ('binary', 'signed'), ('signed', 'signed'))
PE2_ARMS = tuple((arm, 'binary') for arm in ARMS)
BUDGET_PE2 = 48 * 3600.
BUDGET_PE3 = 32 * 3600.
POSITION_PILOT_BUDGET = 4 * 3600.
FORMAL_FILES = [*TRACK_FILES, 'PolarEncoder/polarenc/formal.py', 'PolarEncoder/polarenc/replay.py',
                'PolarEncoder/polarenc/holdout.py', 'PolarEncoder/Docs/Plans/PE3_符号位置实验方案.md']


def armed_eligibility(pilot_dir, pilot_base, data):
    p = read_json(pilot_dir/'plan.json')
    s = read_json(pilot_dir/'summary.json')
    digest = digest_object(p)
    if p['stage'] != 'pilot' or s.get('status') != 'gate_passed' or s.get('plan_digest') != digest:
        raise RuntimeError('A completed, passing PE1 pilot is required')
    for key in ('environment', 'files', 'data_fingerprint', 'source'):
        if p[key] != pilot_base[key]:
            raise RuntimeError(f'Frozen PE1 mismatch: {key}')
    selection = s.get('selected_lambda')
    if selection not in GRID:
        raise RuntimeError('Selected lambda is outside the preregistered grid')
    majority = int(data.valid.labels.bincount(minlength=2).max())
    pilot_seconds = 0.
    for reg in GRID[:GRID.index(selection) + 1]:
        problems = []
        for seed in SEEDS:
            audits = {}
            for arm in ARMS:
                job = Job(seed, reg, arm, epochs=EPOCHS)
                record = read_json(pilot_dir/cell_config(job)/'audit.json')
                if record['identity'] != digest_object({'plan': digest, 'cell': asdict(job)}):
                    raise RuntimeError('Pilot audit/cell identity mismatch')
                audit = record['audit']
                audits[arm] = audit
                if reg == selection:
                    pilot_seconds = max(pilot_seconds, audit['active_seconds'])
            problems += exposure_checks(audits, baseline='binary', majority_correct=majority)
        if bool(problems) != (reg != selection):
            raise RuntimeError('PE1 lambda is not the first passing tier when recomputed')
    return selection, digest, pilot_seconds


def _file_sha(path):
    checksum = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def _formal_cell_replays(job, data, directory, info, digest, device, stop, deadline, clock):
    selected = [site for site in ('embed', 'deep') if getattr(job, site) == 'signed']
    if not selected:
        return True
    path = directory/cell_config(job)
    identity = digest_object({'plan': digest, 'cell': asdict(job)})
    for site in selected:
        output = path/f'replay-{site}.json'
        if output.exists():
            if read_json(output)['identity'] != identity:
                raise RuntimeError('Replay checkpoint identity mismatch')
            continue
        if stop.requested or time.monotonic() >= deadline:
            return False
        snapshot = read_checkpoint(path, identity, complete=True)
        model = best_model(job, data, snapshot, device)
        result = replay_model(model, data.valid, job.batch_size, device,
                              lambda: stop.requested or time.monotonic() >= deadline, site=site)
        if result is None:
            return False
        atomic_json(output, {'identity': identity, 'validation_correct': info['correct'], 'replay': result})
        clock.flush()
    return True


def _run(args, stop, directory, clock):
    device = configure_device(args.device)
    pilot_data = prepare(args.train, stage='pilot')
    pilot_base = manifest_base(pilot_data, device, 'pilot')
    chosen, pilot_digest, per_pilot = armed_eligibility(args.pe1, pilot_base, pilot_data)
    position = args.command == 'position-pilot'
    if position:
        study_data = pilot_data
        pairs = POSITION_ARMS
        seeds = SEEDS
        epochs = EPOCHS
        budget = POSITION_PILOT_BUDGET
        position_digest = None
    else:
        study_data = prepare(args.train, stage='formal')
        pairs = (*PE2_ARMS, *POSITION_ARMS[2:]) if args.joint_position else PE2_ARMS
        seeds = tuple(range(10))
        epochs = 6
        budget = BUDGET_PE2 + (BUDGET_PE3 if args.joint_position else 0.)
        position_digest = None
        if args.joint_position:
            p = read_json(args.joint_position/'plan.json')
            s = read_json(args.joint_position/'summary.json')
            position_digest = digest_object(p)
            if (p['stage'] != 'position-pilot' or p.get('pilot_digest') != pilot_digest or
                p.get('files') != file_hashes(FORMAL_FILES) or p['data_fingerprint'] != pilot_data.fingerprint or
                p['environment'] != pilot_base['environment'] or s.get('status') != 'gate_passed' or
                s.get('plan_digest') != position_digest):
                raise RuntimeError('PE3 joint registration requires a passed matching position pilot')
    jobs = [Job(seed, chosen, embed, deep, epochs=epochs) for seed in seeds for embed, deep in pairs]
    forecast = per_pilot * len(jobs) * (epochs/EPOCHS) * (len(study_data.train.labels)/len(pilot_data.train.labels)) * 1.5
    if forecast > budget:
        raise RuntimeError('Estimated cost for the full matrix exceeds the preregistered budget; no run frozen')
    base = manifest_base(study_data, device, args.command)
    base.update(files=file_hashes(FORMAL_FILES), pilot_digest=pilot_digest, position_digest=position_digest,
                cells=[asdict(job) for job in jobs], seeds=list(seeds), regularizer=chosen, budget_seconds=budget,
                projected_seconds=forecast,
                registry={'pe2_primary': 'signed-binary minus magnitude-binary',
                          'pe3_primary': 'signed-binary minus binary-signed' if len(pairs) > 3 else None,
                          'precision': 'Two-sided 95% paired t interval across seeds; strict practical margin 0.5 pp.',
                          'test': 'official SST-2 dev, independent evaluator only.'},
                holdout='No official dev reading in this process.')
    plan = freeze(directory/'plan.json', base)
    summary_path = directory/'summary.json'
    if summary_path.exists() and read_json(summary_path)['status'] in ('ready_for_holdout', 'gate_passed', 'gate_failed'):
        return read_json(summary_path)
    deadline = clock.deadline(budget, args.minutes)
    majority = int(study_data.valid.labels.bincount(minlength=2).max())
    tallies = {seed: {} for seed in seeds}
    checkpoint_hashes = {}

    def paused():
        status = 'paused' if clock.active < budget else 'budget_exhausted'
        return publish(summary_path, status, clock, plan_digest=plan, complete_cells=sum(map(len, tallies.values())),
                       total_cells=len(jobs))

    for job in jobs:
        result = cell(job, study_data, directory, plan, device, stop, deadline, clock)
        if result is None:
            return paused()
        if not position:
            if not _formal_cell_replays(job, study_data, directory, result, plan, device, stop, deadline, clock):
                return paused()
            if stop.requested or time.monotonic() >= deadline:
                return paused()
            checkpoint_hashes[cell_config(job)] = _file_sha(directory/cell_config(job)/'resume.pt')
        tallies[job.seed][f'{job.embed}-{job.deep}'] = result
    checks = {}
    position_names = {f'{first}-{second}' for first, second in POSITION_ARMS}
    pe2_names = {f'{first}-{second}' for first, second in PE2_ARMS}
    for seed, audits in tallies.items():
        decisions = {}
        if not position:
            decisions['pe2'] = exposure_checks({k: v for k, v in audits.items() if k in pe2_names},
                                                baseline='binary-binary', majority_correct=majority, check_learning=False)
        if position or args.joint_position:
            decisions['pe3'] = exposure_checks({k: v for k, v in audits.items() if k in position_names},
                                                baseline='binary-binary', majority_correct=majority, check_learning=position)
        checks[str(seed)] = decisions
    passed = {key: all(not value[key] for value in checks.values()) for key in next(iter(checks.values()))}
    status = ('gate_passed' if passed['pe3'] else 'gate_failed') if position else 'ready_for_holdout'
    return publish(summary_path, status, clock, plan_digest=plan, complete_cells=len(jobs),
                   checkpoint_sha256=checkpoint_hashes, audits_pass=all(passed.values()), audit_pass_by_family=passed,
                   audits=checks, validation_n=len(study_data.valid.labels))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for cmd in ('position-pilot', 'formal'):
        p = sub.add_parser(cmd)
        p.add_argument('--train', type=Path, default=PROJECT/'data/SST-2/train.tsv')
        p.add_argument('--directory', type=Path, default=PROJECT/f'results/pe-{cmd}-v1')
        p.add_argument('--pe1', type=Path, default=PROJECT/'results/pe1-pilot-v1')
        p.add_argument('--device', default='cuda')
        p.add_argument('--minutes', type=float)
        p.add_argument('--resume', action='store_true', help='Clear an explicit pause request')
        if cmd == 'formal':
            p.add_argument('--joint-position', type=Path, metavar='PASSED_POSITION_PILOT')
    args = parser.parse_args(argv)
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0.):
        parser.error('--minutes must be positive and finite')
    directory = args.directory.resolve()
    with stop_signals() as stop, single_writer(directory):
        clock = StageClock(directory)
        try:
            result = _run(args, DirectoryStop(stop, directory, resume=args.resume), directory, clock)
        finally:
            clock.flush()
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
