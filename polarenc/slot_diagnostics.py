"""Internal-only PE4-D collision and fixed-checkpoint slot folding diagnostics."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .data import prepare
from .holdout import _read_formal, _verified_checkpoint
from .pilot import PROJECT, cell_config, digest_object, file_hashes, freeze, recorded_environment
from .runner import DirectoryStop, atomic_json, best_model, configure_device, read_json, request_pause, single_writer, stop_signals
from .slot_collision import Codebook

STAGE = 'pe4-slot-diagnostics'
SOURCE_DIGEST = 'c275e47c824eaa65662ec735db973e03d8d3a10a7e0023693c13afc965bb8ee7'
FILES = ('PolarEncoder/Docs/Plans/PE4D_碰撞与逐槽重放.md',
         'PolarEncoder/polarenc/slot_diagnostics.py', 'PolarEncoder/polarenc/slot_collision.py')


def _score(logits, labels, original):
    predictions = logits.argmax(1)
    margin = logits[:, 1] - logits[:, 0]
    start_margin = original[:, 1] - original[:, 0]
    diff = margin - start_margin
    nll = float(F.cross_entropy(logits, labels))
    correct = int((predictions == labels).sum())
    flip_count = int((predictions != original.argmax(1)).sum())
    return dict(correct=correct, nll=nll, flip_count=flip_count,
                mean_margin_delta=float(diff.mean()), mean_abs_margin_delta=float(diff.abs().mean()),
                predictions=predictions.tolist(), margins=margin.tolist())


@torch.inference_mode()
def diagnose(model, split, batch_size, device, should_stop=lambda: False):
    """No gradients or updates. Keep the original runner's validation batching."""
    if model.training:
        raise ValueError('Diagnostics require a model already in eval mode')
    if batch_size <= 0 or not len(split.labels):
        raise ValueError('Diagnostics require a positive batch size and nonempty split')
    codebook = Codebook()
    steps = model.steps
    labels = split.labels.cpu()
    logits = {name: [] for name in ('original', *(str(i) for i in range(steps)), 'all')}
    events = torch.zeros(steps, dtype=torch.int64)
    negative = torch.zeros_like(events)
    valid_tokens = 0
    orig_max, additive_max = 0., 0.
    other = [list(range(i)) + list(range(i + 1, steps)) for i in range(steps)]
    for start in range(0, len(labels), batch_size):
        if should_stop():
            return None
        sl = slice(start, start + batch_size)
        x, valid = split.tokens[sl].to(device), split.mask[sl].to(device)
        codes = model.embed_spikes(x, valid)
        if bool(codes[:, ~valid, :].count_nonzero()):
            raise ValueError('PAD must be silent')
        codebook.add(x, valid, codes)
        events += codes.ne(0).sum((1, 2, 3)).cpu()
        negative += codes.lt(0).sum((1, 2, 3)).cpu()
        valid_tokens += int(valid.sum())
        absolute = codes.abs()
        if not torch.equal(codes.ne(0), absolute.ne(0)):
            raise ValueError('Folding may not change an embedding event location')
        original_deep = model.deep_spikes(codes, valid)
        start_logits = model.from_deep(original_deep, valid).cpu().double()
        normal = model(x, valid)[0].cpu().double()
        torch.testing.assert_close(start_logits, normal, atol=1e-6, rtol=1e-5)
        if not torch.equal(start_logits.argmax(1), normal.argmax(1)):
            raise ValueError('Original-code replay predicts differently from normal forward')
        orig_max = max(orig_max, float((start_logits - normal).abs().max()))
        logits['original'].append(start_logits)
        fully_folded = model.deep_spikes(absolute, valid)
        all_logits = model.from_deep(fully_folded, valid).cpu().double()
        logits['all'].append(all_logits)
        accumulated = torch.zeros_like(start_logits)
        for i in range(steps):
            if should_stop():
                return None
            current = codes.clone()
            current[i] = absolute[i]
            result = model.deep_spikes(current, valid)
            if not torch.equal(result[other[i]], original_deep[other[i]]):
                raise ValueError('Folding one slot unexpectedly altered another slot')
            if not torch.equal(result[i], fully_folded[i]):
                raise ValueError('The folded slot unexpectedly depends on other slots')
            patched = model.from_deep(result, valid).cpu().double()
            logits[str(i)].append(patched)
            accumulated += patched - start_logits
        target = all_logits - start_logits
        torch.testing.assert_close(accumulated, target, atol=1e-5, rtol=1e-5)
        additive_max = max(additive_max, float((target - accumulated).abs().max()))
    if should_stop():
        return None
    logits = {k: torch.cat(v) for k, v in logits.items()}
    if any(not bool(v.isfinite().all()) for v in logits.values()):
        raise ValueError('Nonfinite logits in replay')
    original = logits['original']
    n = len(labels)
    replay = {k: _score(v, labels, original) for k, v in logits.items()}
    baseline = replay['original']
    for key, score in replay.items():
        score['delta_accuracy_pp'] = 100 * (score['correct'] - baseline['correct']) / n
        score['flip_pp'] = 100 * score['flip_count'] / n
        score['delta_nll'] = score['nll'] - baseline['nll']
    collision = codebook.summarize()
    if should_stop():
        return None
    if collision['token_occurrences'] != valid_tokens:
        raise ValueError('Collision and replay valid-token counts disagree')
    return dict(n=n, ids=split.ids.tolist(), labels=labels.tolist(), signed_source=True,
                collision=collision, replay=replay, valid_tokens=valid_tokens,
                checks=dict(original_logit_max_abs=orig_max, additive_logit_max_abs=additive_max,
                            exact_unchanged_other_slots=True, exact_event_support=True),
                event_count_by_slot=events.tolist(), negative_count_by_slot=negative.tolist())


def _run(args, directory, source, stop):
    device = configure_device(args.device)
    data = prepare(args.train, stage='formal')
    prior, prior_digest, jobs, hashes, _, gates = _read_formal(source)
    if (prior_digest != SOURCE_DIGEST or len(jobs) != 50 or gates.get('pe2') is not True
            or prior['data_fingerprint'] != data.fingerprint or prior['environment'] != recorded_environment(device)):
        raise ValueError('Requires the exact audited PE2/PE3 source, training dataset and environment')
    sb = [job for job in jobs if (job.embed, job.deep) == ('signed', 'binary')]
    if [job.seed for job in sb] != list(range(10)):
        raise ValueError('Expected the complete signed-binary seed family')
    plan = dict(version=1, stage=STAGE, source_plan_digest=prior_digest, environment=prior['environment'],
                data_fingerprint=data.fingerprint, panel='original SST-2 internal validation only',
                files={**prior['files'], **file_hashes(FILES)},
                cells={str(j.seed): {'source_job': asdict(j), 'checkpoint_sha256': hashes[cell_config(j)]} for j in sb})
    digest = freeze(directory / 'plan.json', plan)
    deadline = math.inf if args.minutes is None else time.monotonic() + args.minutes * 60.
    stopped = lambda: stop.requested or time.monotonic() >= deadline
    counts = {}
    expected_ids, expected_labels = data.valid.ids.tolist(), data.valid.labels.tolist()
    for job in sb:
        if stopped():
            break
        seed = str(job.seed)
        spec = plan['cells'][seed]
        identity = digest_object({'plan': prior_digest, 'cell': spec['source_job']})
        path = directory / f'seed-{job.seed:02d}.json'
        meta = dict(plan_digest=digest, source_identity=identity, **spec)
        if path.exists():
            result = read_json(path)
            if result['metadata'] != meta or result['record_digest'] != digest_object(result['diagnosis']):
                raise ValueError('Saved diagnostic has changed; refuse to mix runs')
            payload = result['diagnosis']
        else:
            state = _verified_checkpoint(source / cell_config(job), identity, spec['checkpoint_sha256'])
            model = best_model(job, data, state, device)
            payload = diagnose(model, data.valid, job.batch_size, device, stopped)
            if payload is None:
                break
            if (payload['n'], payload['replay']['original']['correct']) != (state['best']['n'], state['best']['correct']):
                raise ValueError('Replay did not reproduce original checkpoint validation count')
            atomic_json(path, dict(metadata=meta, diagnosis=payload, record_digest=digest_object(payload)))
            print(f'Seed {job.seed:02}: collisions and replay committed', flush=True)
        if payload['ids'] != expected_ids or payload['labels'] != expected_labels:
            raise ValueError('Diagnostic panel changed')
        counts[seed] = {k: payload[k] for k in ('n', 'collision', 'valid_tokens', 'checks',
                                               'event_count_by_slot', 'negative_count_by_slot')}
        counts[seed]['replay'] = {name: {k: v for k, v in score.items() if k not in ('predictions', 'margins')}
                                  for name, score in payload['replay'].items()}
    result = dict(status='complete' if len(counts) == len(sb) else 'paused',
                  plan_digest=digest, completed=len(counts), total=len(sb), per_seed=counts)
    atomic_json(directory / 'summary.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run, pause = sub.add_parser('run'), sub.add_parser('pause')
    for p in (run, pause):
        p.add_argument('--directory', type=Path, default=PROJECT / 'results/pe4-slot-diagnostics-v1')
    run.add_argument('--source', type=Path, default=PROJECT / 'results/pe-joint-v1')
    run.add_argument('--train', type=Path, default=PROJECT / 'data/SST-2/train.tsv')
    run.add_argument('--device', default='cuda')
    run.add_argument('--minutes', type=float)
    run.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    directory = args.directory.resolve(strict=args.command == 'pause')
    if args.command == 'pause':
        if read_json(directory / 'plan.json').get('stage') != STAGE:
            parser.error('Pause requires a PE4-D diagnostic directory')
        request_pause(directory)
        return
    source = args.source.resolve(strict=True)
    if directory.is_relative_to(source) or source.is_relative_to(directory):
        parser.error('Output directory cannot overlap the source run')
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error('--minutes must be positive and finite')
    with stop_signals() as flag, single_writer(directory):
        result = _run(args, directory, source, DirectoryStop(flag, directory, resume=args.resume))
    print(json.dumps({k: v for k, v in result.items() if k != 'per_seed'}), flush=True)


if __name__ == '__main__':
    main()
