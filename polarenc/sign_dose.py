"""PE5 sign dose: a synthetic smoke command and a separate opt-in training command."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from .data import DataSplit, prepare
from .formal import _file_sha
from .frozen_probe import PREFIX, SOURCE_DIGEST, _assert_prefix
from .holdout import _read_formal, _verified_checkpoint
from .pilot import PROJECT, cell_config, digest_object, file_hashes, freeze, recorded_environment
from .runner import (DirectoryStop, atomic_json, best_model, configure_device, read_checkpoint, read_json,
                     request_pause, single_writer, stop_signals, train, validation)
from .sign_dose_model import DoseJob

SMOKE_DIR = PROJECT / 'results/pe5-dose-smoke-v1'
TRAIN_DIR = PROJECT / 'results/pe5-dose-train-v1'
STAGES = {'smoke': 'pe5-dose-smoke', 'train': 'pe5-dose-train'}
PLAN_FILES = ('PolarEncoder/Docs/Plans/PE5_符号剂量方案.md',
              'PolarEncoder/polarenc/sign_dose.py', 'PolarEncoder/polarenc/sign_dose_model.py',
              'PolarEncoder/polarenc/frozen_probe.py', 'PolarEncoder/polarenc/frozen_probe_model.py')
SLOTS = (0, 1, 2, 3)
# Both nested and counterbalanced; freeze by seed number, not the PE4-D impact ranking.
TWO = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2), (0, 1), (2, 3), (0, 2), (1, 3))
ONE = (0, 2, 0, 1, 3, 2, 1, 3, 0, 1)


def matrix(smoke: bool):
    if smoke:
        return {0: {0: (), 2: TWO[0], 4: SLOTS}}
    return {i: {0: (), 1: (ONE[i],), 2: pair, 4: SLOTS} for i, pair in enumerate(TWO)}


def synthetic_data(vocab_size: int, max_len: int):
    if vocab_size < 4 or max_len < 3:
        raise ValueError('Synthetic exercise expects a usable SB vocabulary and context size')
    rng = torch.Generator(device='cpu').manual_seed(1813)

    def split(n, offset):
        lengths = torch.randint(2, min(14, max_len) + 1, (n,), generator=rng)
        mask = torch.arange(max_len)[None, :] < lengths[:, None]
        tokens = torch.randint(2, vocab_size, (n, max_len), generator=rng).masked_fill(~mask, 0)
        labels = torch.randperm(n, generator=rng) % 2
        return DataSplit(ids=torch.arange(offset, offset + n), tokens=tokens, mask=mask, labels=labels)

    training, valid = split(32, 0), split(16, 32)
    cal = DataSplit(**{k: getattr(training, k)[:16] for k in ('ids', 'tokens', 'mask', 'labels')})
    payload = {'fixture': 'synthetic-no-raw-data-v1', 'vocab_size': vocab_size, 'max_len': max_len}
    for name, part in (('train', training), ('valid', valid), ('calibration', cal)):
        payload[name] = {k: getattr(part, k).tolist() for k in ('ids', 'tokens', 'mask', 'labels')}
    return SimpleNamespace(vocab_size=vocab_size, train=training, valid=valid, calibration=cal,
                           fingerprint=digest_object(payload))


def _name(seed, k):
    return f'seed-{seed:02d}/dose-{k}'


def _source(source):
    parent, digest, jobs, hashes, _, gates = _read_formal(source)
    if digest != SOURCE_DIGEST or len(jobs) != 50 or gates.get('pe2') is not True:
        raise ValueError('Requires the registered, passing joint source run')
    jobs = {j.seed: j for j in jobs if (j.embed, j.deep) == ('signed', 'binary')}
    if set(jobs) != set(range(10)) or any(j.steps != len(SLOTS) for j in jobs.values()):
        raise ValueError('Requires the full four-slot SB family')
    return parent, jobs, hashes


def _source_state(source, job, hashes):
    name = cell_config(job)
    identity = digest_object({'plan': SOURCE_DIGEST, 'cell': asdict(job)})
    record = _verified_checkpoint(source / name, identity, hashes[name])
    return record['best']['model']


def _files(parent):
    return {**parent['files'], **file_hashes(PLAN_FILES)}


def _plan(mode, parent, jobs, hashes, data, environment):
    smoke = mode == 'smoke'
    return dict(version=1, stage=STAGES[mode], source_plan_digest=SOURCE_DIGEST,
                files=_files(parent), environment=environment, data_fingerprint=data.fingerprint,
                panel='generated IDs only; no source text' if smoke else 'official SST-2 train; original internal split only',
                selection='best internal validation accuracy, ties earliest',
                cells={_name(s, k): dict(seed=s, dose=k, signed_slots=list(subset), reader_seed=4200 + s,
                                           epochs=1 if smoke else 6, batch_size=8 if smoke else 64,
                                           regularizer=.20, source_job=asdict(jobs[s]),
                                           source_sha256=hashes[cell_config(jobs[s])])
                       for s, row in matrix(smoke).items() for k, subset in row.items()})


def _approved_smoke(directory, expected_plan):
    recorded = read_json(directory / 'plan.json')
    summary = read_json(directory / 'summary.json')
    if (recorded != expected_plan or summary.get('plan_digest') != digest_object(recorded)
            or summary.get('status') != 'smoke_complete' or summary.get('doses') != [0, 2, 4]
            or summary.get('total_cells') != 3 or summary.get('completed_cells') != 3
            or summary.get('forced_resume_verified') is not True
            or summary.get('cells', {}).keys() != expected_plan['cells'].keys()):
        raise ValueError('Actual training requires a complete matching synthetic smoke including forced resume')
    for name, audit in summary['cells'].items():
        if (_file_sha(directory / name / 'resume.pt') != audit.get('checkpoint_sha256')
                or audit.get('completed_steps') != 4 or audit.get('frozen_prefix_unchanged') is not True
                or audit.get('validation_reproduced') is not True):
            raise ValueError(f'Smoke checkpoint or audit does not match: {name}')
    return summary['plan_digest']


def _jobs(spec, source_job, source_state):
    return DoseJob(source_job=source_job, source_state=source_state, signed_slots=tuple(spec['signed_slots']),
                   seed=spec['reader_seed'], epochs=spec['epochs'], batch_size=spec['batch_size'],
                   regularizer=spec['regularizer'])


@torch.inference_mode()
def _audit_pair(jobs, data, device, stopped):
    models = {}
    suffix = None
    for dose, job in jobs.items():
        model = job.model(data.vocab_size).eval()
        got = model.state_dict()
        _assert_prefix(got, job.source_state)
        if any(p.requires_grad == k.startswith(PREFIX) for k, p in model.named_parameters()):
            raise ValueError('Mismatch between frozen prefix and trainable suffix')
        candidate = {k: v for k, v in got.items() if not k.startswith(PREFIX)}
        if suffix is not None and (suffix.keys() != candidate.keys()
                                   or any(not torch.equal(v, suffix[k]) for k, v in candidate.items())):
            raise ValueError('Downstream initialization must match across doses')
        suffix = candidate
        models[dose] = model.to(device)
    batch_size = next(iter(jobs.values())).batch_size
    calibration = data.calibration
    pos, neg = (torch.zeros(len(SLOTS), dtype=torch.int64) for _ in range(2))
    retained = {k: torch.zeros_like(neg) for k in jobs}
    for start in range(0, len(calibration.labels), batch_size):
        if stopped():
            return None
        sl = slice(start, start + batch_size)
        ids, valid = calibration.tokens[sl].to(device), calibration.mask[sl].to(device)
        raw, _ = models[4].prefix_outputs(ids, valid)
        if not bool(((raw == -1) | (raw == 0) | (raw == 1)).all()) or bool(raw[:, ~valid, :].count_nonzero()):
            raise ValueError('The frozen source must emit exact ternary codes with silent PAD')
        positive = (raw == 1).sum((1, 2, 3)).cpu()
        negative = (raw == -1).sum((1, 2, 3)).cpu()
        pos += positive
        neg += negative
        for dose, model in models.items():
            raw_check, consumed = model.prefix_outputs(ids, valid)
            expected = raw.abs()
            idx = list(jobs[dose].signed_slots)
            expected[idx] = raw[idx]
            if (not torch.equal(raw, raw_check) or not torch.equal(consumed, expected)
                    or not torch.equal(consumed.ne(0), raw.ne(0))):
                raise ValueError('A dose changed the source, event support, or nominal sign routing')
            retained[dose] += consumed.lt(0).sum((1, 2, 3)).cpu()
    if not bool((pos > 0).all()) or not bool((neg > 0).all()):
        raise ValueError('Both sign tails must be exercised on every slot')
    for dose, job in jobs.items():
        if retained[dose].tolist() != [int(neg[i]) if i in job.signed_slots else 0 for i in SLOTS]:
            raise ValueError('Unexpected retained negative symbol counts')
    return dict(shared_initial_suffix=True, identical_event_support=True, silent_pad=True,
                valid_tokens=int(calibration.mask.sum()), positive_by_slot=pos.tolist(), negative_by_slot=neg.tolist(),
                retained_negative_by_dose={str(k): v.tolist() for k, v in retained.items()})


def _forced_resume(job, data, cell_dir, identity, device, stop, deadline, stopped):
    """Smoke only. Persist proof of a nonzero cursor before resuming the cell."""
    marker = cell_dir / 'interruption.json'
    proof = dict(identity=identity, completed_steps=1, epoch=0, next_batch=1)
    if marker.exists():
        if read_json(marker) != proof:
            raise ValueError('Mismatched smoke resume evidence')
        return True
    if stopped():
        return False
    snapshot = read_checkpoint(cell_dir, identity) if (cell_dir / 'resume.pt').exists() else None
    if snapshot is None or snapshot['completed_steps'] == 0:
        outcome = train(job, data, cell_dir, identity, device, stop=stop, deadline=deadline, max_new_steps=1)
        if outcome != 'paused':
            raise ValueError('The smoke test failed to save the requested partial cursor')
        if not (cell_dir / 'resume.pt').exists():
            return False
        snapshot = read_checkpoint(cell_dir, identity)
    if snapshot['completed_steps'] == 0 and stopped():
        return False
    if snapshot['complete'] or any(snapshot[key] != val for key, val in proof.items()):
        raise ValueError('The smoke interruption did not land after the first optimizer step')
    atomic_json(marker, proof)
    return True


def _run(args, directory, source, stop):
    smoke = args.command == 'smoke'
    if not smoke and not args.authorize_training:
        raise ValueError('Actual training is not authorized')
    parent, originals, hashes = _source(source)
    device = configure_device(args.device)
    environment = recorded_environment(device)
    source_zero = _source_state(source, originals[0], hashes)
    fixture = synthetic_data(source_zero['token_embedding.weight'].shape[0], originals[0].max_len)
    if smoke:
        data, smoke_digest = fixture, None
    else:
        # Refuse before even preparing SST-2 if the engineering smoke is missing.
        smoke_digest = _approved_smoke(args.smoke_directory, _plan('smoke', parent, originals, hashes, fixture, environment))
        data = prepare(args.train, stage='formal')
        if data.fingerprint != parent['data_fingerprint']:
            raise ValueError('Actual training split or source vocabulary has changed')
    plan = _plan(args.command, parent, originals, hashes, data, environment)
    if not smoke:
        plan['validated_smoke_digest'] = smoke_digest
    digest = freeze(directory / 'plan.json', plan)
    deadline = math.inf if args.minutes is None else time.monotonic() + args.minutes * 60.
    stopped = lambda: stop.requested or time.monotonic() >= deadline
    audits, pairs = {}, {}
    resume_verified = False

    def publish(status):
        report = dict(status=status, plan_digest=digest, completed_cells=len(audits), total_cells=len(plan['cells']),
                      doses=[0, 2, 4] if smoke else [0, 1, 2, 4], cells=audits, paired_audits=pairs)
        if smoke:
            report['forced_resume_verified'] = resume_verified
            report['scope'] = 'synthetic only; no accuracy comparisons or real training'
        atomic_json(directory / 'summary.json', report)
        return report

    for s, row in matrix(smoke).items():
        if stopped():
            return publish('paused')
        source_state = source_zero if s == 0 else _source_state(source, originals[s], hashes)
        specs = {k: plan['cells'][_name(s, k)] for k in row}
        jobs = {k: _jobs(spec, originals[s], source_state) for k, spec in specs.items()}
        result = _audit_pair(jobs, data, device, stopped)
        if result is None:
            return publish('paused')
        pairs[str(s)] = result
        for k, job in jobs.items():
            if stopped():
                return publish('paused')
            name = _name(s, k)
            cell_dir = directory / name
            if cell_dir.resolve() != cell_dir:
                raise ValueError('Cell directory must not redirect')
            identity = digest_object({'plan': digest, 'cell': specs[k]})
            if smoke and k == 2:
                resume_verified = _forced_resume(job, data, cell_dir, identity, device, stop, deadline, stopped)
                if not resume_verified or stopped():
                    return publish('paused')

            def emit(message, **kwargs):
                if not smoke or 'resume epoch' in message:
                    print(message, **kwargs)

            if train(job, data, cell_dir, identity, device, stop=stop, deadline=deadline,
                     checkpoint_every=128, emit=emit) != 'complete' or stopped():
                return publish('paused')
            record = read_checkpoint(cell_dir, identity, complete=True)
            steps = math.ceil(len(data.train.labels) / job.batch_size) * job.epochs
            if record['completed_steps'] != steps or record['epoch'] != job.epochs or record['next_batch'] != 0:
                raise ValueError('Checkpoint does not match the registered training budget')
            _assert_prefix(record['model'], source_state)
            _assert_prefix(record['best']['model'], source_state)
            val = validation(best_model(job, data, record, device), data.valid, job.batch_size, device, stopped)
            if val is None:
                return publish('paused')
            if (val['n'], val['correct']) != (record['best']['n'], record['best']['correct']):
                raise ValueError('Best checkpoint does not reproduce its validation count')
            if not math.isclose(val['nll'], record['best']['nll'], rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError('Best checkpoint does not reproduce its validation loss')
            audit = dict(identity=identity, completed_steps=steps, trainable_params=record['params'],
                         frozen_prefix_unchanged=True, validation_reproduced=True,
                         checkpoint_sha256=_file_sha(cell_dir / 'resume.pt'))
            if not smoke:
                audit.update(best_epoch=record['best']['epoch'], internal_validation=val, history=record['history'])
            audits[name] = audit
            print(f'{name}: verified ({steps} steps; {"synthetic smoke" if smoke else "internal training"})', flush=True)
            publish('running')
    if len({a['trainable_params'] for a in audits.values()}) != 1:
        raise ValueError('Trainable parameter counts differ across registered doses')
    return publish('smoke_complete' if smoke else 'internal_training_complete')


def _disjoint(a, b):
    return not (a.is_relative_to(b) or b.is_relative_to(a))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for mode in ('smoke', 'train', 'pause'):
        p = sub.add_parser(mode)
        p.add_argument('--directory', type=Path, default={'smoke': SMOKE_DIR, 'train': TRAIN_DIR, 'pause': None}[mode],
                       required=mode == 'pause')
        if mode == 'pause':
            continue
        p.add_argument('--source', type=Path, default=PROJECT / 'results/pe-joint-v1')
        p.add_argument('--device', default='cuda')
        p.add_argument('--minutes', type=float)
        p.add_argument('--resume', action='store_true')
        if mode == 'train':
            p.add_argument('--authorize-training', action='store_true', help='Run only after direct approval to train')
            p.add_argument('--smoke-directory', type=Path, default=SMOKE_DIR)
            p.add_argument('--train', type=Path, default=PROJECT / 'data/SST-2/train.tsv')
    args = parser.parse_args(argv)
    if args.command == 'train' and not args.authorize_training:
        parser.error('Actual training requires explicit --authorize-training; use smoke for synthetic checks')
    directory = args.directory.resolve(strict=args.command == 'pause')
    plan_path = directory / 'plan.json'
    if args.command == 'pause':
        if read_json(plan_path).get('stage') not in STAGES.values():
            parser.error('Pause requires a PE5 directory')
        request_pause(directory)
        return
    if plan_path.exists() and read_json(plan_path).get('stage') != STAGES[args.command]:
        parser.error('Do not reuse another stage directory')
    source = args.source.resolve(strict=True)
    if not _disjoint(directory, source):
        parser.error('Output must not overlap the frozen source directory')
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error('--minutes must be positive and finite')
    if args.command == 'train':
        args.smoke_directory = args.smoke_directory.resolve(strict=True)
        if not _disjoint(directory, args.smoke_directory) or not _disjoint(source, args.smoke_directory):
            parser.error('Actual training, smoke and frozen source must be separate directories')
    with stop_signals() as flag, single_writer(directory):
        result = _run(args, directory, source, DirectoryStop(flag, directory, resume=args.resume))
    print(json.dumps({k: v for k, v in result.items() if k not in ('cells', 'paired_audits')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
