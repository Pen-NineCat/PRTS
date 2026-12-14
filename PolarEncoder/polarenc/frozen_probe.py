"""PE4 preregistration, interruptible matched retraining, and gated external evaluation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import time

import torch

from .data import prepare
from .frozen_probe_model import ProbeJob
from .holdout import _read_formal, _verified_checkpoint
from .pilot import (PROJECT, StageClock, cell_config, digest_object, file_hashes,
                    freeze, recorded_environment)
from .runner import (DirectoryStop, atomic_json, best_model, configure_device, read_checkpoint,
                     read_json, request_pause, single_writer, stop_signals, train, validation)

ARMS = ('signed', 'abs', 'mb')
SEEDS = tuple(range(10))
BATCH_SIZE = 64
EPOCHS = 6
REGULARIZER = .20
TRAIN_BUDGET_SECONDS = 4 * 3600.
INTERNAL_MAX_DROP_PP = 2.
PREFIX = ('token_embedding.', 'position_embedding.', 'embed.')
SOURCE_DIGEST = 'c275e47c824eaa65662ec735db973e03d8d3a10a7e0023693c13afc965bb8ee7'
IMDB = {
    'source': 'https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz',
    'sha1': '01ada507287d82875905620988597833ad4e0903',
    'md5': '7c2ac02c03563afcf9b574c7e56c153a',
    'sha256': 'c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe',
    'panel': 'aclImdb/test/{neg,pos} (25000 whole-review labels, first 64 tokens)',
}
NEW_FILES = ('PolarEncoder/Docs/Plans/PE4_冻结编码器判别实验.md',
             *(f'PolarEncoder/polarenc/{name}.py' for name in
               ('frozen_probe', 'frozen_probe_model', 'frozen_probe_eval')))


def _relative(seed, arm):
    return f'seed-{seed:02d}/{arm}'


def _sha_file(path, algorithms=('sha256',)):
    hashes = {name: hashlib.new(name) for name in algorithms}
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            for h in hashes.values():
                h.update(block)
    return {name: h.hexdigest() for name, h in hashes.items()}


def _record_path(root, seed, arm):
    target = root / _relative(seed, arm)
    if target.resolve() != target:
        raise ValueError(f'Cell path must not redirect: {target}')
    return target


def _make_plan(source, data, environment):
    formal, formal_digest, jobs, hashes, _, gate = _read_formal(source)
    if (formal_digest != SOURCE_DIGEST or len(jobs) != 50 or gate.get('pe2') is not True
            or formal['data_fingerprint'] != data.fingerprint):
        raise ValueError('PE4 requires the registered, passing PE2/PE3 joint source and matching train split')
    originals = {(job.seed, job.embed): job for job in jobs if job.deep == 'binary'}
    cells = {}
    for seed in SEEDS:
        for arm in ARMS:
            job = originals[seed, 'magnitude' if arm == 'mb' else 'signed']
            name = cell_config(job)
            cells[_relative(seed, arm)] = {'source_job': asdict(job), 'source_name': name,
                                          'source_sha256': hashes[name], 'source_seed': seed,
                                          'arm': arm, 'reader_seed': 4200 + seed}
    plan = dict(version=1, stage='pe4-frozen-prefix', source_plan_digest=formal_digest,
                files={**formal['files'], **file_hashes(NEW_FILES)}, environment=environment,
                data_fingerprint=data.fingerprint, external_holdout=IMDB, cells=cells,
                settings=dict(batch_size=BATCH_SIZE, epochs=EPOCHS, regularizer=REGULARIZER,
                              theta_init=.4, window=.25, lr=3e-4, clipping=1.,
                              budget_seconds=TRAIN_BUDGET_SECONDS),
                analysis=dict(main='signed-minus-abs', t95_df=9, practical_margin_pp=.5,
                              internal_max_drop_pp=INTERNAL_MAX_DROP_PP, external_accuracy_floor=.60))
    return plan, originals


def _probe_job(originals, source, cell, cache):
    name = cell['source_name']
    job = originals[cell['source_seed'], cell['source_job']['embed']]
    if name not in cache:
        identity = digest_object({'plan': SOURCE_DIGEST, 'cell': cell['source_job']})
        record = _verified_checkpoint(source / name, identity, cell['source_sha256'])
        cache[name] = (record['best']['model'], record['best']['correct'], record['best']['n'])
    state, correct, n = cache[name]
    reader = ProbeJob(source_job=job, source_state=state, arm=cell['arm'], seed=cell['reader_seed'],
                      epochs=EPOCHS, batch_size=BATCH_SIZE, regularizer=REGULARIZER)
    return reader, correct, n


def _cell_identity(plan_digest, cell):
    return digest_object({'plan': plan_digest, 'cell': cell})


def _assert_prefix(state, expected):
    keys = {k for k in expected if k.startswith(PREFIX)}
    if not keys or keys != {k for k in state if k.startswith(PREFIX)}:
        raise ValueError('Frozen prefix keys do not match the original checkpoint')
    if any(not torch.equal(state[k], expected[k]) for k in keys):
        raise ValueError('Frozen prefix differs from the original checkpoint')


@torch.no_grad()
def _check_pair_init_and_codes(jobs, data, device, should_stop):
    models = {}
    suffix = None
    for arm, (job, _, _) in jobs.items():
        torch.manual_seed(job.seed)
        model = job.model(data.vocab_size)
        got = model.state_dict()
        _assert_prefix(got, job.source_state)
        if any(param.requires_grad == name.startswith(PREFIX) for name, param in model.named_parameters()):
            raise ValueError('Every prefix parameter must be frozen and every suffix parameter trainable')
        tail = {k: v for k, v in got.items() if not k.startswith(PREFIX)}
        if not tail or (suffix is not None and
                        (tail.keys() != suffix.keys() or any(not torch.equal(v, suffix[k]) for k, v in tail.items()))):
            raise ValueError('Matched suffix initialization differs')
        suffix = tail
        models[arm] = model.to(device).eval()
    counts = {'positive_by_slot': torch.zeros(jobs['signed'][0].source_job.steps, dtype=torch.int64),
              'negative_by_slot': torch.zeros(jobs['signed'][0].source_job.steps, dtype=torch.int64)}
    cs = data.calibration
    valid_total = 0
    for start in range(0, len(cs.labels), BATCH_SIZE):
        if should_stop():
            return None
        rows = slice(start, start + BATCH_SIZE)
        ids, valid = cs.tokens[rows].to(device), cs.mask[rows].to(device)
        raw, signed = models['signed'].prefix_outputs(ids, valid)
        raw_abs, absolute = models['abs'].prefix_outputs(ids, valid)
        if (not torch.equal(raw, raw_abs) or not torch.equal(raw, signed)
                or not torch.equal(absolute, signed.abs())
                or not torch.equal(absolute.ne(0), signed.ne(0))
                or not bool(((raw == -1) | (raw == 0) | (raw == 1)).all())
                or bool(raw[:, ~valid, :].count_nonzero())):
            raise ValueError('Expected exact absolute-value intervention on a shared ternary code with silent PAD')
        valid_total += int(valid.sum())
        counts['positive_by_slot'] += (raw == 1).sum((1, 2, 3)).cpu()
        counts['negative_by_slot'] += (raw == -1).sum((1, 2, 3)).cpu()
    if not valid_total or any(bool((c < 1).any()) for c in counts.values()):
        raise ValueError('Both symbol tails must occur in every slot on the training calibration sample')
    return dict(same_initial_suffix=True, exact_shared_support=True, valid_tokens=valid_total,
                denominator_per_slot=valid_total * jobs['signed'][0].source_job.width,
                **{k: v.tolist() for k, v in counts.items()})


def _audit_cell(cell_dir, identity, job, original_correct, original_n, data, device, should_stop):
    ckpt_path = cell_dir / 'resume.pt'
    checksum = _sha_file(ckpt_path)['sha256']
    checkpoint = read_checkpoint(cell_dir, identity, complete=True)
    for state in (checkpoint['model'], checkpoint['best']['model']):
        _assert_prefix(state, job.source_state)
    if (checkpoint['epoch'] != EPOCHS or checkpoint['next_batch'] != 0
            or checkpoint['completed_steps'] != EPOCHS * math.ceil(len(data.train.labels) / BATCH_SIZE)):
        raise ValueError('Unexpected optimizer budget in completed checkpoint')
    model = best_model(job, data, checkpoint, device)
    got = validation(model, data.valid, BATCH_SIZE, device, should_stop)
    if got is None:
        return None
    if (got['correct'], got['n']) != (checkpoint['best']['correct'], checkpoint['best']['n']):
        raise ValueError('Selected checkpoint does not reproduce internal validation count')
    assert original_n == got['n']
    audit = dict(identity=identity, sha256=checksum, validation=got, prefix_unchanged=True,
                 original_correct=original_correct, best_epoch=checkpoint['best']['epoch'],
                 trainable_params=checkpoint['params'], completed_steps=checkpoint['completed_steps'],
                 history=checkpoint['history'])
    atomic_json(cell_dir / 'audit.json', audit)
    return audit


def _train_locked(args, directory, source, stop):
    clock = StageClock(directory)
    try:
        device = configure_device(args.device)
        data = prepare(args.train, stage='formal')
        plan, originals = _make_plan(source, data, recorded_environment(device))
        digest = freeze(directory / 'plan.json', plan)
        output = directory / 'summary.json'
        if output.exists():
            previous = read_json(output)
            if previous['plan_digest'] != digest:
                raise ValueError('Training summary belongs to another frozen plan')
            if previous['status'] == 'ready_for_holdout':
                return previous
        deadline = clock.deadline(TRAIN_BUDGET_SECONDS, args.minutes)
        should_stop = lambda: stop.requested or time.monotonic() >= deadline
        audits, pair_checks = {}, {}

        def publish(status):
            if status == 'paused' and clock.active >= TRAIN_BUDGET_SECONDS:
                status = 'budget_exhausted'
            report = dict(status=status, plan_digest=digest, total_cells=len(plan['cells']),
                          complete_cells=len(audits), pair_audits=pair_checks,
                          checkpoint_sha256={k: v['sha256'] for k, v in audits.items()})
            if status == 'ready_for_holdout':
                params = {a['trainable_params'] for a in audits.values()}
                if len(params) != 1:
                    raise ValueError('Arms do not have matched trainable parameter counts')
                diff_pp = [100 * (audits[_relative(s, 'signed')]['validation']['correct'] -
                                  audits[_relative(s, 'signed')]['original_correct']) / len(data.valid.labels)
                           for s in SEEDS]
                report['internal'] = dict(signed_minus_original_pp=diff_pp, mean_pp=mean(diff_pp),
                                          readable=mean(diff_pp) >= -INTERNAL_MAX_DROP_PP)
                report['trainable_params'] = params.pop()
            atomic_json(output, report)
            return report

        for seed in SEEDS:
            if should_stop():
                return publish('paused')
            cache = {}
            jobs = {arm: _probe_job(originals, source, plan['cells'][_relative(seed, arm)], cache)
                    for arm in ARMS}
            audit = _check_pair_init_and_codes(jobs, data, device, should_stop)
            if audit is None:
                return publish('paused')
            pair_checks[str(seed)] = audit
            for arm, (job, original_correct, original_n) in jobs.items():
                name = _relative(seed, arm)
                cell_dir = _record_path(directory, seed, arm)
                identity = _cell_identity(digest, plan['cells'][name])
                if should_stop():
                    return publish('paused')
                path = cell_dir / 'audit.json'
                if path.exists():
                    audit = read_json(path)
                    if (audit['identity'] != identity
                            or audit['sha256'] != _sha_file(cell_dir / 'resume.pt')['sha256']
                            or audit.get('prefix_unchanged') is not True):
                        raise ValueError(f'Completed cell audit/checkpoint mismatch: {name}')
                else:
                    print(f'{name}: train or resume', flush=True)
                    status = train(job, data, cell_dir, identity, device, stop=stop, deadline=deadline,
                                   checkpoint_every=128, on_checkpoint=clock.flush)
                    if status != 'complete' or should_stop():
                        return publish('paused')
                    audit = _audit_cell(cell_dir, identity, job, original_correct, original_n,
                                        data, device, should_stop)
                    if audit is None:
                        return publish('paused')
                audits[name] = audit
                publish('training')
        return publish('ready_for_holdout')
    finally:
        clock.flush()


def _resume_score(path, metadata):
    record = read_json(path)
    if record.get('metadata') != metadata or record.get('record_digest') != digest_object(record.get('score')):
        raise ValueError(f'External prediction cell has changed: {path}')
    return record['score']


def _exact_input_overlap(train_split, eval_split, should_stop):
    # Matching model inputs is stricter than comparing raw review prefixes: includes UNKs.
    examples = {(x.tobytes(), m.tobytes()) for x, m in
                zip(train_split.tokens.numpy(), train_split.mask.numpy(), strict=True)}
    count = 0
    for x, m in zip(eval_split.tokens.numpy(), eval_split.mask.numpy(), strict=True):
        if should_stop():
            return None
        count += (x.tobytes(), m.tobytes()) in examples
    return count


def _evaluate_locked(args, directory, source, stop):
    from .frozen_probe_eval import load_imdb, score_model, summarize_probe

    until = None if args.minutes is None else time.monotonic() + 60. * args.minutes
    should_stop = lambda: stop.requested or (until is not None and time.monotonic() >= until)
    device = configure_device(args.device)
    data = prepare(args.train, stage='formal')
    plan, originals = _make_plan(source, data, recorded_environment(device))
    digest = digest_object(plan)
    if read_json(directory / 'plan.json') != plan:
        raise ValueError('Evaluation does not match training plan, environment, code or input data')
    ready = read_json(directory / 'summary.json')
    hashes = ready['checkpoint_sha256']
    if (ready['status'] != 'ready_for_holdout' or ready['plan_digest'] != digest
            or ready['complete_cells'] != len(plan['cells']) or hashes.keys() != plan['cells'].keys()
            or ready['pair_audits'].keys() != {str(seed) for seed in SEEDS}
            or any(a.get('same_initial_suffix') is not True or a.get('exact_shared_support') is not True
                   for a in ready['pair_audits'].values())):
        raise ValueError('Complete frozen matrix and passing implementation audits required before external access')
    signed_diffs = []
    for name, cell in plan['cells'].items():
        if should_stop():
            return dict(status='paused_before_holdout')
        job, original_correct, original_n = _probe_job(originals, source, cell, {})
        cell_dir = _record_path(directory, cell['source_seed'], cell['arm'])
        identity = _cell_identity(digest, cell)
        trained = _verified_checkpoint(cell_dir, identity, hashes[name])
        _assert_prefix(trained['model'], job.source_state)
        _assert_prefix(trained['best']['model'], job.source_state)
        a = read_json(cell_dir / 'audit.json')
        if (a['identity'] != identity or a['sha256'] != hashes[name] or a['prefix_unchanged'] is not True
                or a['original_correct'] != original_correct or a['validation']['n'] != original_n
                or a['validation']['correct'] != trained['best']['correct']):
            raise ValueError(f'Training audit and checkpoint disagree: {name}')
        if cell['arm'] == 'signed':
            signed_diffs.append(100 * (trained['best']['correct'] - original_correct) / original_n)
        del job, trained
    internal = dict(signed_minus_original_pp=signed_diffs, mean_pp=mean(signed_diffs),
                    readable=mean(signed_diffs) >= -INTERNAL_MAX_DROP_PP)
    if internal != ready['internal']:
        raise ValueError('Internal readout adequacy does not match verified checkpoints')
    if should_stop():
        return dict(status='paused_before_holdout')
    archive_hash = _sha_file(args.archive, ('sha1', 'md5', 'sha256'))
    if any(value != IMDB[key] for key, value in archive_hash.items()):
        raise ValueError('IMDb archive bytes do not match the preregistered release')
    output = directory / 'holdout'
    run_digest = freeze(output / 'run.json', dict(plan_digest=digest, checkpoint_sha256=hashes,
                                                  archive_hash=archive_hash, external_holdout=IMDB))
    loaded = load_imdb(args.archive, data.vocab, should_stop=should_stop)
    if loaded is None:
        return dict(status='paused_during_holdout_preparation', run_digest=run_digest)
    split, metadata = loaded
    if len(split.labels) != 25000 or split.labels.bincount(minlength=2).tolist() != [12500, 12500]:
        raise ValueError('Evaluation must use all official test rows')
    overlap = _exact_input_overlap(data.train, split, should_stop)
    if overlap is None:
        return dict(status='paused_during_holdout_preparation', run_digest=run_digest)
    metadata['exact_encoded_train_overlap_rows'] = overlap
    sample_digest = digest_object({'ids': split.ids.tolist(), 'labels': split.labels.tolist()})
    results = {s: {} for s in SEEDS}
    for name, cell in plan['cells'].items():
        if should_stop():
            break
        seed, arm = cell['source_seed'], cell['arm']
        identity = _cell_identity(digest, cell)
        cell_dir = _record_path(directory, seed, arm)
        path = _record_path(output, seed, arm) / 'predictions.json'
        details = dict(run_digest=run_digest, identity=identity, checkpoint_sha256=hashes[name],
                       sample_digest=sample_digest, seed=seed, arm=arm)
        if path.exists():
            score = _resume_score(path, details)
        else:
            job, _, _ = _probe_job(originals, source, cell, {})
            trained = _verified_checkpoint(cell_dir, identity, hashes[name])
            model = best_model(job, data, trained, device)
            del trained
            score = score_model(model, split, BATCH_SIZE, device, should_stop=should_stop)
            del model
            if score is None:
                break
            atomic_json(path, dict(metadata=details, record_digest=digest_object(score), score=score))
            print(f'{name}: external predictions committed', flush=True)
        results[seed][arm] = score
    complete = sum(map(len, results.values()))
    report = dict(status='paused', plan_digest=digest, run_digest=run_digest, dataset=metadata,
                  complete_cells=complete, total_cells=len(plan['cells']))
    if complete == len(plan['cells']):
        summary = summarize_probe(results, split)
        contrast = summary['primary']['interval_decision']
        readable = internal['readable'] and all(summary['mean_accuracy'][a] >= .60 for a in ('signed', 'mb'))
        report.update(status='complete', results=summary, internal=internal,
                      interpretation=contrast if readable else 'insufficient_readout_adequacy')
    atomic_json(output / 'summary.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('train', 'evaluate', 'pause'):
        p = sub.add_parser(command)
        p.add_argument('--directory', type=Path, default=PROJECT / 'results/pe4-frozen-prefix-v1')
        if command == 'pause':
            continue
        p.add_argument('--source', type=Path, default=PROJECT / 'results/pe-joint-v1')
        p.add_argument('--train', type=Path, default=PROJECT / 'data/SST-2/train.tsv')
        p.add_argument('--device', default='cuda')
        p.add_argument('--minutes', type=float)
        p.add_argument('--resume', action='store_true', help='Clear explicit pause marker under the writer lock')
        if command == 'evaluate':
            p.add_argument('--archive', type=Path, default=PROJECT / 'data/aclImdb_v1.tar.gz')
    args = parser.parse_args(argv)
    directory = args.directory.resolve(strict=args.command != 'train')
    if args.command == 'pause':
        if read_json(directory / 'plan.json').get('stage') != 'pe4-frozen-prefix':
            parser.error('pause requires a PE4 experiment directory')
        request_pause(directory)
        return
    source = args.source.resolve(strict=True)
    if directory.is_relative_to(source) or source.is_relative_to(directory):
        parser.error('The new experiment directory must be separate from the frozen source directory')
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0.):
        parser.error('--minutes must be positive and finite')
    with stop_signals() as flag, single_writer(directory):
        stop = DirectoryStop(flag, directory, resume=args.resume)
        run = _train_locked if args.command == 'train' else _evaluate_locked
        result = run(args, directory, source, stop)
    print(json.dumps({k: v for k, v in result.items() if k in
                      {'status', 'plan_digest', 'run_digest', 'complete_cells', 'total_cells', 'interpretation'}},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
