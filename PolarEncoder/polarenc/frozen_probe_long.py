"""PE4-L: extend matched readers from sealed six-epoch checkpoints in a new directory."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import mean
import time

import torch

from .data import prepare
from .frozen_probe import (BATCH_SIZE, EPOCHS as FROM_EPOCH, IMDB, _assert_prefix,
                           _cell_identity, _exact_input_overlap, _make_plan, _probe_job,
                           _record_path, _relative, _resume_score, _sha_file)
from .frozen_probe_eval import _check_cell, score_model
from .holdout import _verified_checkpoint
from .pilot import PROJECT, StageClock, digest_object, file_hashes, freeze, recorded_environment
from .runner import (DirectoryStop, atomic_file, atomic_json, configure_device, read_checkpoint,
                     read_json, request_pause, single_writer, stop_signals, train, validation)

SEEDS = (0, 1, 2)
ARMS = ('signed', 'abs')
TO_EPOCH = 24
BUDGET_SECONDS = 3 * 3600.
STAGE = 'pe4-long'
PARENT_DIGEST = '81b6eec631b096b3a0301c37ac4465071c06a47e852ce9b87f3fd9fbe7d1f8fb'
NEW_FILES = ('PolarEncoder/Docs/Plans/PE4L_长训练诊断.md',
             'PolarEncoder/polarenc/frozen_probe_long.py',
             'PolarEncoder/polarenc/frozen_probe_long_panel.py')


def _context(args):
    device = configure_device(args.device)
    data = prepare(args.train, stage='formal')
    environment = recorded_environment(device)
    parent_plan, originals = _make_plan(args.source, data, environment)
    actual = read_json(args.parent / 'plan.json')
    if actual != parent_plan or digest_object(actual) != PARENT_DIGEST:
        raise ValueError('Requires the registered PE4 run with unchanged training data, source, and device')
    parent = read_json(args.parent / 'summary.json')
    if (parent.get('status') != 'ready_for_holdout' or parent.get('plan_digest') != PARENT_DIGEST
            or parent.get('complete_cells') != len(parent_plan['cells'])
            or parent.get('checkpoint_sha256', {}).keys() != parent_plan['cells'].keys()):
        raise ValueError('The complete sealed PE4 training matrix is required')
    cells = {}
    for seed in SEEDS:
        check = parent['pair_audits'][str(seed)]
        if check.get('same_initial_suffix') is not True or check.get('exact_shared_support') is not True:
            raise ValueError('Cannot extend a pair without valid PE4 initialization and support audits')
        for arm in ARMS:
            name = _relative(seed, arm)
            cells[name] = dict(spec=parent_plan['cells'][name], parent_sha256=parent['checkpoint_sha256'][name])
    plan = dict(version=1, stage=STAGE, parent_digest=PARENT_DIGEST,
                source_plan_digest=parent_plan['source_plan_digest'], data_fingerprint=data.fingerprint,
                files={**parent_plan['files'], **file_hashes(NEW_FILES)}, environment=environment,
                epochs=[FROM_EPOCH, TO_EPOCH], seeds=list(SEEDS), arms=list(ARMS), cells=cells,
                settings=parent_plan['settings'], stage_budget_seconds=BUDGET_SECONDS,
                panel=dict(source=IMDB['source'], sha256=IMDB['sha256'], member='aclImdb/train/{neg,pos}',
                           n=25000, front_tokens=64),
                estimand='(signed6-abs6)-(signed24-abs24), fixed epochs, three-seed descriptive spread')
    return plan, originals, data, device


def _load_parent(args, originals, cell, batches):
    spec = cell['spec']
    seed, arm = spec['source_seed'], spec['arm']
    job, _, _ = _probe_job(originals, args.source, spec, {})
    path = _record_path(args.parent, seed, arm)
    identity = _cell_identity(PARENT_DIGEST, spec)
    state = _verified_checkpoint(path, identity, cell['parent_sha256'])
    _assert_complete(state, job.source_state, FROM_EPOCH, batches)
    return replace(job, epochs=TO_EPOCH), state


def _assert_complete(state, prefix_state, epoch, batches):
    if (state['complete'] is not True or state['epoch'] != epoch or state['next_batch'] != 0
            or state['completed_steps'] != epoch * batches or len(state['history']) != epoch
            or [row['epoch'] for row in state['history']] != list(range(1, epoch + 1))):
        raise ValueError('Checkpoint is not a fully validated boundary at the required epoch')
    _assert_prefix(state['model'], prefix_state)
    _assert_prefix(state['best']['model'], prefix_state)


def _extended_state(parent, new_identity):
    # Only change lineage and control state. Model, optimizer, epoch/cursor,
    # history, accumulators and RNG remain precisely those of the source.
    if parent.get('complete') is not True or parent.get('next_batch') != 0:
        raise ValueError('Start only from a completed checkpoint at an epoch boundary')
    return dict(parent, identity=new_identity, complete=False)


def _install(parent, directory, identity):
    with single_writer(directory):
        target = directory / 'resume.pt'
        if not target.exists():
            state = _extended_state(parent, identity)
            atomic_file(target, lambda f: torch.save(state, f))


def _load_last(job, data, state, device):
    model = job.model(data.vocab_size).to(device)
    model.load_state_dict(state['model'])
    return model.eval()


def _audit_extension(parent, end, job, batches):
    _assert_complete(end, job.source_state, TO_EPOCH, batches)
    if end['history'][:FROM_EPOCH] != parent['history'] or end['params'] != parent['params']:
        raise ValueError('Extended checkpoint diverges from the original six-epoch history or parameter count')


def _train(args, stop, clock):
    directory = args.directory
    plan, originals, data, device = _context(args)
    digest = freeze(directory / 'plan.json', plan)
    output = directory / 'summary.json'
    if output.exists():
        old = read_json(output)
        if old['plan_digest'] != digest:
            raise ValueError('Previous summary does not belong to the frozen long-run plan')
        if old['status'] == 'ready_for_holdout':
            return old
    deadline = clock.deadline(BUDGET_SECONDS, args.minutes)
    stopped = lambda: stop.requested or time.monotonic() >= deadline
    batches = math.ceil(len(data.train.labels) / BATCH_SIZE)
    completed = {}

    def publish(status):
        if status == 'paused' and clock.active >= BUDGET_SECONDS:
            status = 'budget_exhausted'
        state = dict(status=status, plan_digest=digest, complete_cells=len(completed),
                     total_cells=len(plan['cells']), cells=completed)
        atomic_json(output, state)
        return state

    for name, cell in plan['cells'].items():
        if stopped():
            return publish('paused')
        job, parent = _load_parent(args, originals, cell, batches)
        spec = cell['spec']
        cell_dir = _record_path(directory, spec['source_seed'], spec['arm'])
        identity = _cell_identity(digest, cell)
        _install(parent, cell_dir, identity)
        print(f'{name}: extend to epoch {TO_EPOCH}', flush=True)
        outcome = train(job, data, cell_dir, identity, device, stop=stop, deadline=deadline,
                        checkpoint_every=128, on_checkpoint=clock.flush)
        if outcome != 'complete' or stopped():
            return publish('paused')
        end = read_checkpoint(cell_dir, identity, complete=True)
        _audit_extension(parent, end, job, batches)
        val = validation(_load_last(job, data, end, device), data.valid, BATCH_SIZE, device, stopped)
        if val is None:
            return publish('paused')
        if val['correct'] != end['history'][-1]['valid']['correct'] or val['n'] != len(data.valid.labels):
            raise ValueError('Last checkpoint did not reproduce the final internal validation count')
        completed[name] = dict(identity=identity, checkpoint_sha256=_sha_file(cell_dir / 'resume.pt')['sha256'],
                               history=end['history'], added_steps=end['completed_steps'] - parent['completed_steps'],
                               trainable_params=end['params'], final_validation=val)
        publish('training')
    return publish('ready_for_holdout')


def _verified_final(args, digest, name, cell, ready, job, parent, batches):
    cell_dir = _record_path(args.directory, cell['spec']['source_seed'], cell['spec']['arm'])
    record = ready['cells'][name]
    identity = _cell_identity(digest, cell)
    if record['identity'] != identity:
        raise ValueError('Long-run audit identity mismatch')
    end = _verified_checkpoint(cell_dir, identity, record['checkpoint_sha256'])
    _audit_extension(parent, end, job, batches)
    repeated, logged = record['final_validation'], end['history'][-1]['valid']
    if (record['history'] != end['history'] or record['added_steps'] != (TO_EPOCH - FROM_EPOCH) * batches
            or record['trainable_params'] != end['params']
            or (repeated['n'], repeated['correct']) != (logged['n'], logged['correct'])
            or not math.isclose(repeated['nll'], logged['nll'], rel_tol=1e-6, abs_tol=1e-8)):
        raise ValueError('Last checkpoint disagrees with the sealed training audit')
    return end


def _diagnose(scores, split):
    labels, ids = split.labels.tolist(), split.ids.tolist()
    n = len(ids)
    per_seed = {}
    for seed in SEEDS:
        row = {}
        for epoch in (FROM_EPOCH, TO_EPOCH):
            checked = {arm: _check_cell(scores[seed, epoch, arm], ids, labels, seed, arm) for arm in ARMS}
            a, b = (checked[arm][1] for arm in ARMS)
            row[str(epoch)] = {arm: checked[arm][0] for arm in ARMS}
            row[str(epoch)].update(gap_pp=100*(sum(a)-sum(b))/n,
                                   signed_only=sum(i and not j for i, j in zip(a, b, strict=True)),
                                   abs_only=sum(j and not i for i, j in zip(a, b, strict=True)))
        first, last = row[str(FROM_EPOCH)], row[str(TO_EPOCH)]
        row['gap_shrunk_pp'] = first['gap_pp'] - last['gap_pp']
        row['gain_pp'] = {a: 100*(last[a]['correct']-first[a]['correct'])/n for a in ARMS}
        per_seed[str(seed)] = row

    def aggregate(points):
        return dict(mean=mean(points), range=[min(points), max(points)])

    return dict(per_seed=per_seed, n=n, label_counts={str(y): labels.count(y) for y in (0, 1)},
                gap_shrunk_pp=aggregate([r['gap_shrunk_pp'] for r in per_seed.values()]),
                gain_pp={a: aggregate([r['gain_pp'][a] for r in per_seed.values()]) for a in ARMS},
                gap_pp_by_epoch={str(e): aggregate([r[str(e)]['gap_pp'] for r in per_seed.values()])
                                 for e in (FROM_EPOCH, TO_EPOCH)},
                epoch_accuracy={str(e): {a: mean(r[str(e)][a]['accuracy'] for r in per_seed.values())
                                         for a in ARMS} for e in (FROM_EPOCH, TO_EPOCH)})


def _evaluate(args, stop):
    from .frozen_probe_long_panel import load_long_panel

    directory = args.directory
    deadline = math.inf if args.minutes is None else time.monotonic() + args.minutes * 60
    stopped = lambda: stop.requested or time.monotonic() >= deadline
    plan, originals, data, device = _context(args)
    digest = digest_object(plan)
    if read_json(directory / 'plan.json') != plan:
        raise ValueError('No matching frozen long-run plan exists')
    ready = read_json(directory / 'summary.json')
    if (ready.get('status') != 'ready_for_holdout' or ready.get('plan_digest') != digest
            or ready.get('complete_cells') != len(plan['cells'])
            or ready.get('cells', {}).keys() != plan['cells'].keys()):
        raise ValueError('Complete, audited long-training matrix required before opening the external archive')
    batches = math.ceil(len(data.train.labels) / BATCH_SIZE)
    checkpoints = {}
    for name, cell in plan['cells'].items():
        if stopped():
            return {'status': 'paused_before_holdout'}
        job, start = _load_parent(args, originals, cell, batches)
        end = _verified_final(args, digest, name, cell, ready, job, start, batches)
        checkpoints[name] = (job, start['model'], end['model'])
    output = directory / 'holdout'
    run_digest = freeze(output / 'run.json', dict(plan_digest=digest, panel=plan['panel'],
                        checkpoints={name: [cell['parent_sha256'], ready['cells'][name]['checkpoint_sha256']]
                                     for name, cell in plan['cells'].items()}))
    loaded = load_long_panel(args.archive, data.vocab, expected_sha256=plan['panel']['sha256'], should_stop=stopped)
    if loaded is None:
        return {'status': 'paused_preparing_holdout'}
    split, metadata = loaded
    if len(split.labels) != 25000 or split.labels.bincount(minlength=2).tolist() != [12500, 12500]:
        raise ValueError('Expected full 25,000-row labeled IMDb training archive panel')
    overlap = _exact_input_overlap(data.train, split, stopped)
    if overlap is None:
        return {'status': 'paused_preparing_holdout'}
    metadata['exact_encoded_train_overlap_rows'] = overlap
    sample_digest = digest_object(dict(ids=split.ids.tolist(), labels=split.labels.tolist()))
    scores = {}

    def publish(status):
        report = dict(status=status, plan_digest=digest, run_digest=run_digest, dataset=metadata,
                      complete_cells=len(scores), total_cells=len(plan['cells']) * 2)
        if status == 'complete':
            report['results'] = _diagnose(scores, split)
        atomic_json(output / 'summary.json', report)
        return report

    for name, (job, first, last) in checkpoints.items():
        cell = plan['cells'][name]
        seed, arm = cell['spec']['source_seed'], cell['spec']['arm']
        for epoch, state, sha in ((FROM_EPOCH, first, cell['parent_sha256']),
                                  (TO_EPOCH, last, ready['cells'][name]['checkpoint_sha256'])):
            if stopped():
                return publish('paused')
            path = _record_path(output, seed, arm) / f'epoch-{epoch:02d}.json'
            identity = dict(run_digest=run_digest, sample_digest=sample_digest, seed=seed, arm=arm,
                            epoch=epoch, checkpoint_sha256=sha)
            if path.exists():
                score = _resume_score(path, identity)
            else:
                model = _load_last(job, data, {'model': state}, device)
                score = score_model(model, split, BATCH_SIZE, device, should_stop=stopped)
                del model
                if score is None:
                    return publish('paused')
                atomic_json(path, dict(metadata=identity, score=score, record_digest=digest_object(score)))
                print(f'{name}: epoch {epoch} external predictions saved', flush=True)
            scores[seed, epoch, arm] = score
    return publish('complete')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('train', 'evaluate', 'pause'):
        p = sub.add_parser(name)
        p.add_argument('--directory', type=Path, default=PROJECT / 'results/pe4-long-v1')
        if name == 'pause':
            continue
        p.add_argument('--parent', type=Path, default=PROJECT / 'results/pe4-frozen-prefix-v1')
        p.add_argument('--source', type=Path, default=PROJECT / 'results/pe-joint-v1')
        p.add_argument('--train', type=Path, default=PROJECT / 'data/SST-2/train.tsv')
        p.add_argument('--device', default='cuda')
        p.add_argument('--minutes', type=float)
        p.add_argument('--resume', action='store_true')
        if name == 'evaluate':
            p.add_argument('--archive', type=Path, default=PROJECT / 'data/aclImdb_v1.tar.gz')
    args = parser.parse_args(argv)
    args.directory = args.directory.resolve(strict=args.command != 'train')
    if args.command == 'pause':
        if read_json(args.directory / 'plan.json').get('stage') != STAGE:
            parser.error('Pause requires a PE4-L experiment directory')
        request_pause(args.directory)
        return
    for key in ('parent', 'source'):
        other = getattr(args, key).resolve(strict=True)
        if args.directory.is_relative_to(other) or other.is_relative_to(args.directory):
            parser.error('The new experiment directory must not overlap either source directory')
        setattr(args, key, other)
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error('--minutes must be positive and finite')
    with stop_signals() as flag, single_writer(args.directory):
        stop = DirectoryStop(flag, args.directory, resume=args.resume)
        if args.command == 'train':
            clock = StageClock(args.directory)
            try:
                report = _train(args, stop, clock)
            finally:
                clock.flush()
        else:
            report = _evaluate(args, stop)
    print(json.dumps({k: report[k] for k in ('status', 'complete_cells', 'total_cells', 'plan_digest', 'run_digest')
                      if k in report}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
