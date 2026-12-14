"""PE8: one paired seed on two training sources, never open an official test split."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import time

import torch

from .audit import audit_model, exposure_checks
from .data import OFFICIAL_TRAIN_SHA256
from .new_domain_panel import AMAZON
from .pilot import PROJECT, TRACK_FILES, digest_object, file_hashes, freeze, recorded_environment
from .runner import (DirectoryStop, Job, _plain, atomic_file, atomic_json, best_model, configure_device,
                     read_checkpoint, read_json, request_pause, single_writer, stop_signals, train, validation)
from .source_domain_data import freeze_sources, prepare_sources, thaw_sources

STAGE = 'pe8-source-domain-pilot'
DOMAINS = ('sst2', 'amazon')
ARMS = {'MB': 'magnitude', 'SB': 'signed'}
CELLS = tuple((d, a) for d in DOMAINS for a in ARMS)
JOBS = {a: Job(seed=0, regularizer=.20, embed=mode, epochs=3, batch_size=64) for a, mode in ARMS.items()}
SIZES = {'train': 2048, 'valid': 512, 'calibration': 512}
FILES = (*TRACK_FILES, 'PolarEncoder/Docs/Plans/PE8_训练域与符号四格方案.md',
         *(f'PolarEncoder/polarenc/{f}.py' for f in ('source_domain_pilot', 'source_domain_data', 'new_domain_panel',
                                                    'frozen_probe_eval', 'yelp_panel')))


def _sha_file(path, stopped):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while not stopped():
            block = stream.read(1024 * 1024)
            if not block:
                return h.hexdigest()
            h.update(block)
    return None


def _check_sources(sources):
    if set(sources) != set(DOMAINS):
        raise ValueError('SST-2 and Amazon bundles are both required')
    vocab = sources['sst2'].vocab
    for domain in DOMAINS:
        bundle = sources[domain]
        if bundle.vocab != vocab or bundle.vocab_size != len(vocab):
            raise ValueError('All four cells must share identical vocabulary IDs')
        seen = set()
        for name, size in SIZES.items():
            split = getattr(bundle, name)
            ids = set(split.ids.tolist())
            if (len(split.labels) != size or split.labels.bincount(minlength=2).tolist() != [size // 2] * 2
                    or len(ids) != size or seen & ids):
                raise ValueError(f'{domain}/{name}: disjoint IDs or balanced size check failed')
            seen.update(ids)
    return vocab


def _load_inputs(args, stopped):
    directory = args.directory
    cache = directory / 'encoded-inputs.pt'
    plan = directory / 'plan.json'
    if plan.exists():
        previous = read_json(plan)
        # Verify inputs originally used to build the sealed cache, not another path with the same basename.
        source_hashes = ((args.train, OFFICIAL_TRAIN_SHA256), (args.amazon, AMAZON['sha256']))
        for path, expected in source_hashes:
            got = _sha_file(path, stopped)
            if got is None:
                return None
            if got != expected:
                raise ValueError(f'Raw input bytes differ from the sealed training release: {path.name}')
        got = _sha_file(cache, stopped)
        if got is None:
            return None
        if got != previous['encoded_cache_sha256']:
            raise ValueError('Prepared training cache SHA-256 differs from the frozen PE8 pilot')
        return thaw_sources(torch.load(cache, weights_only=True, map_location='cpu')), got
    sources = prepare_sources(args.train, args.amazon, stopped=stopped)
    if sources is None or stopped():
        return None
    _check_sources(sources)
    atomic_file(cache, lambda f: torch.save(freeze_sources(sources), f))
    got = _sha_file(cache, stopped)
    return None if got is None else (sources, got)


def _new_cpu_model(job, size):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(job.seed)
        return job.model(size)


def _initial_hash(job, bundle):
    model = _new_cpu_model(job, bundle.vocab_size)
    summary = {name: [list(t.shape), str(t.dtype), hashlib.sha256(t.detach().numpy().tobytes()).hexdigest()]
               for name, t in model.named_parameters() if t.requires_grad}
    return digest_object(summary)


def _make_plan(args, device, stopped):
    loaded = _load_inputs(args, stopped)
    if loaded is None:
        return None
    sources, cache_digest = loaded
    vocab = _check_sources(sources)
    initial = {f'{d}/{a}': _initial_hash(JOBS[a], sources[d]) for d, a in CELLS}
    if len(set(initial.values())) != 1:
        raise AssertionError('All cells must start with the same raw parameter tensors before calibration')
    plan = dict(stage=STAGE, version=1, files=file_hashes(FILES), environment=recorded_environment(device),
                raw_input_sha256=dict(sst2=OFFICIAL_TRAIN_SHA256, amazon=AMAZON['sha256']),
                encoded_cache_sha256=cache_digest, vocab_size=len(vocab), vocab_sha256=digest_object(list(vocab)),
                cells={f'{d}/{a}': asdict(JOBS[a]) for d, a in CELLS}, initial_parameter_digests=initial,
                training_splits={d: sources[d].metadata for d in DOMAINS},
                fingerprints={d: sources[d].fingerprint for d in DOMAINS},
                forced_pause=dict(domain='sst2', arm='MB', after_step=1),
                purpose='single-seed workflow gate only; no outside evaluation or formal multi-seed training')
    return sources, freeze(args.directory / 'plan.json', plan)


def _baseline(job, bundle, path, identity, device, stopped):
    if path.exists():
        saved = read_json(path)
        if saved.get('identity') != identity or saved.get('record_digest') != digest_object(saved.get('record')):
            raise ValueError('Untrained baseline does not match the frozen cell')
        return saved['record']
    if stopped():
        return None
    model = _new_cpu_model(job, bundle.vocab_size).to(device)
    calibrated = _plain(model.calibrate(bundle.calibration.tokens, bundle.calibration.mask, job.batch_size))
    val = validation(model, bundle.valid, job.batch_size, device, stopped)
    if val is None:
        return None
    record = dict(valid=val, calibration=calibrated)
    atomic_json(path, dict(identity=identity, record=record, record_digest=digest_object(record)))
    return record


def _audit_cell(job, bundle, checkpoint, baseline, device, stopped):
    picked = max(checkpoint['history'], key=lambda h: (h['valid']['correct'], -h['epoch']))
    best = checkpoint['best']
    n = len(bundle.valid.labels)
    batches = len(bundle.train.labels) // job.batch_size
    if (len(checkpoint['history']) != job.epochs or checkpoint['completed_steps'] != job.epochs * batches
            or (checkpoint['epoch'], checkpoint['next_batch']) != (job.epochs, 0)
            or (best['epoch'], best['correct'], best['n']) != (picked['epoch'], picked['valid']['correct'], n)
            or best['nll'] != picked['valid']['nll'] or baseline['calibration'] != checkpoint['calibration']):
        raise AssertionError('Budget, calibration or earliest-best selection does not match the pilot protocol')
    if any((h['train_steps'], h['train_samples'], h['valid']['n']) != (batches, len(bundle.train.labels), n)
           for h in checkpoint['history']):
        raise AssertionError('Per-epoch counts do not match the protocol')
    original = _new_cpu_model(job, bundle.vocab_size).state_dict()
    for name in ('token_embedding.weight', 'head.weight'):
        if torch.equal(original[name], best['model'][name]):
            raise AssertionError(f'End-to-end learning gate failed: {name} did not change')
    model = best_model(job, bundle, checkpoint, device)
    audit = audit_model(model, bundle.valid, job.batch_size, device, stopped)
    if audit is None:
        return None
    if ((audit['correct'], audit['n']) != (best['correct'], n)
            or not math.isclose(audit['nll'], best['nll'], rel_tol=0., abs_tol=1e-9)):
        raise AssertionError('Selected checkpoint prediction counts/loss do not replay')
    audit.update(params=checkpoint['params'], best_epoch=best['epoch'], completed_steps=checkpoint['completed_steps'],
                 baseline=baseline['valid'], calibration=baseline['calibration'],
                 epochs=[{k: h[k] for k in ('epoch', 'valid', 'train_steps', 'train_samples', 'loss', 'ce')}
                         for h in checkpoint['history']])
    return audit


def _finish(args, stop):
    directory = args.directory
    deadline = None if args.minutes is None else time.monotonic() + args.minutes * 60
    stopped = lambda: stop.requested or (deadline is not None and time.monotonic() >= deadline)
    device = configure_device(args.device)
    loaded = _make_plan(args, device, stopped)
    if loaded is None:
        return dict(status='paused_preparing_inputs')
    sources, plan_digest = loaded
    proof_path = directory / 'forced-pause.json'
    results = {}

    def publish(status):
        summary = dict(status=status, plan_digest=plan_digest, cells=4, completed_cells=len(results), results=results,
                       formal_training_authorized=False)
        if proof_path.exists():
            summary['forced_pause'] = read_json(proof_path)
        if status == 'pilot_complete':
            summary['exposure_screen'] = {}
            for domain in DOMAINS:
                pair = {a: results[f'{domain}/{a}']['audit'] for a in ARMS}
                notes = exposure_checks(pair, baseline='MB', majority_correct=256, check_learning=False)
                for arm, result in pair.items():
                    if result['correct'] < 282:  # >= 55% of 512.
                        notes.append(f'{arm}: internal accuracy below 55% screen')
                summary['exposure_screen'][domain] = notes
        atomic_json(directory / 'summary.json', summary)
        return {k: v for k, v in summary.items() if k != 'results'}

    for domain, arm in CELLS:
        if stopped():
            return publish('paused')
        job, bundle = JOBS[arm], sources[domain]
        name = f'{domain}/{arm}'
        path = directory / domain / arm
        identity = digest_object(dict(plan=plan_digest, cell=name))
        baseline = _baseline(job, bundle, path / 'initial.json', identity, device, stopped)
        if baseline is None:
            return publish('paused')
        first = (domain, arm) == CELLS[0]
        record_path = path / 'resume.pt'
        if first and not proof_path.exists():
            k_before = read_checkpoint(path, identity)['completed_steps'] if record_path.exists() else 0
            if k_before > 1:
                raise AssertionError('First cell progressed without the forced pause proof')
            if k_before == 0:
                train(job, bundle, path, identity, device, stop=stop, deadline=deadline, max_new_steps=1)
            if not record_path.exists():
                return publish('paused')
            record = read_checkpoint(path, identity)
            if record['completed_steps'] == 0 and stopped():
                return publish('paused')
            if (record['completed_steps'], record['epoch'], record['next_batch'], record['complete']) != (1, 0, 1, False):
                raise AssertionError('Forced pause must preserve exactly one committed step')
            got = _sha_file(record_path, lambda: False)
            freeze(proof_path, dict(identity=identity, plan_digest=plan_digest, cell=name, committed_steps=1,
                                    next_batch_zero_based=1, checkpoint_sha256=got))
            return publish('forced_pause_after_one_step')
        if first:
            proof = read_json(proof_path)
            current = read_checkpoint(path, identity)
            if (proof['identity'] != identity or proof['plan_digest'] != plan_digest or proof['committed_steps'] != 1
                    or proof['next_batch_zero_based'] != 1 or current['completed_steps'] < 1):
                raise ValueError('Forced pause proof is inconsistent')
            if current['completed_steps'] == 1:
                if _sha_file(record_path, lambda: False) != proof['checkpoint_sha256']:
                    raise ValueError('The paused step-one checkpoint has changed')
                if not args.resume:
                    return publish('forced_pause_after_one_step')
            del current
        outcome = train(job, bundle, path, identity, device, stop=stop, deadline=deadline)
        if outcome != 'complete' or stopped():
            return publish('paused')
        record = read_checkpoint(path, identity, complete=True)
        audit = _audit_cell(job, bundle, record, baseline, device, stopped)
        if audit is None:
            return publish('paused')
        info = dict(identity=identity, checkpoint_sha256=_sha_file(record_path, lambda: False), audit=audit)
        freeze(path / 'audit.json', info)
        results[name] = info
        print(f'{name}: {audit["completed_steps"]} steps, best epoch {audit["best_epoch"]}; replay verified', flush=True)
    if len({cell['audit']['params'] for cell in results.values()}) != 1:
        raise AssertionError('The four cells do not have equal parameter budgets')
    return publish('pilot_complete')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('pilot', 'pause'):
        p = sub.add_parser(name)
        p.add_argument('--directory', type=Path, default=PROJECT / 'results/pe8-source-pilot-v1')
        if name == 'pause':
            continue
        p.add_argument('--train', type=Path, default=PROJECT / 'data/SST-2/train.tsv')
        p.add_argument('--amazon', type=Path, default=PROJECT / 'data/pe7/amazon_review_polarity_csv.tgz')
        p.add_argument('--device', default='cuda')
        p.add_argument('--resume', action='store_true')
        p.add_argument('--minutes', type=float)
    args = parser.parse_args(argv)
    args.directory = args.directory.resolve(strict=args.command == 'pause')
    plan = args.directory / 'plan.json'
    if plan.exists() and read_json(plan).get('stage') != STAGE:
        parser.error('Choose a PE8 pilot directory, never an old stage')
    if args.command == 'pause':
        request_pause(args.directory)
        return
    for label in ('train', 'amazon'):
        path = getattr(args, label).resolve(strict=True)
        if path.is_relative_to(args.directory) or args.directory.is_relative_to(path.parent):
            parser.error('Output must be separate from the raw inputs')
        setattr(args, label, path)
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error('--minutes must be positive and finite')
    with single_writer(args.directory), stop_signals() as signal:
        summary = _finish(args, DirectoryStop(signal, args.directory, resume=args.resume))
    print(summary, flush=True)


if __name__ == '__main__':
    main()
