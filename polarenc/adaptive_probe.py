"""PE9-S: one four-cell synthetic smoke with an exact interrupted-UA replay."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

import torch
import torch.nn.functional as F

from .adaptive_probe_model import ADAPTIVE_ARMS, PREFIX_PARAMETER_NAMES, PREFIX_STATE_NAMES, SUFFIX_STATE_NAMES, AdaptiveProbeJob
from .data import DataSplit
from .frozen_probe import SOURCE_DIGEST, _sha_file
from .frozen_probe_model import ProbeJob
from .holdout import _read_formal, _verified_checkpoint
from .model import _HardPolar
from .pilot import PROJECT, cell_config, digest_object, file_hashes, freeze, recorded_environment
from .runner import (DirectoryStop, atomic_json, configure_device, order_for_epoch, read_checkpoint,
                     read_json, request_pause, single_writer, stop_signals, train)
from .yelp_transfer import _verify_budget

STAGE = 'pe9-adaptive-smoke'
SOURCE_SEED, READER_SEED, BATCH, STEPS = 0, 4200, 8, 4
CELLS = (*ADAPTIVE_ARMS, 'UA-control')
SYNTHETIC = {'train': (32, 520128), 'valid': (16, 520129), 'calibration': (8, 520130)}
FILES = ('PolarEncoder/Docs/Plans/PE9_同起点冻结解冻方案.md',
         'PolarEncoder/Docs/Plans/PE9S_一次合成冒烟协议.md',
         *(f'PolarEncoder/polarenc/{m}.py' for m in ('adaptive_probe', 'adaptive_probe_model', 'frozen_probe',
                                                    'frozen_probe_model', 'holdout', 'yelp_transfer')))


def _tensor_digest(state):
    return digest_object({name: [list(t.shape), str(t.dtype), hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()]
                          for name, t in state.items()})


def _fixtures(vocab_size):
    if vocab_size < 3:
        raise ValueError('Need at least one real vocabulary ID for the synthetic smoke')
    blocks = {}
    for name, (n, seed) in SYNTHETIC.items():
        rng = torch.Generator(device='cpu').manual_seed(seed)
        lens = torch.randint(4, 13, (n,), generator=rng)
        tokens = torch.randint(2, vocab_size, (n, 12), generator=rng)
        mask = torch.arange(12)[None, :] < lens[:, None]
        labels = torch.arange(n).remainder(2)
        blocks[name] = DataSplit(torch.arange(n), tokens.masked_fill(~mask, 0), mask, labels)
    fingerprint = _tensor_digest({f'{name}.{k}': getattr(split, k) for name, split in blocks.items()
                                  for k in ('ids', 'tokens', 'mask', 'labels')})
    return SimpleNamespace(vocab_size=vocab_size, **blocks), fingerprint


def _read_source(source):
    formal, digest, matrix, hashes, _, gates = _read_formal(source)
    if digest != SOURCE_DIGEST or len(matrix) != 50 or gates.get('pe2') is not True:
        raise ValueError('Smoke requires the original audited PE2 joined source')
    job, = [j for j in matrix if (j.seed, j.embed, j.deep) == (SOURCE_SEED, 'signed', 'binary')]
    name = cell_config(job)
    sha = hashes[name]
    identity = digest_object({'plan': digest, 'cell': asdict(job)})
    record = _verified_checkpoint(source / name, identity, sha)
    best = _verify_budget(record, formal['data']['splits']['valid']['rows'])
    prefix = {k: t.detach().cpu().clone() for k, t in best['model'].items() if k in PREFIX_STATE_NAMES}
    if set(prefix) != set(PREFIX_STATE_NAMES):
        raise ValueError('PE2 source is missing planned PE9 prefix tensors')
    if prefix['token_embedding.weight'].shape[0] != formal['data']['vocab_size']:
        raise ValueError('PE2 model shape differs from its declared frozen vocabulary size')
    provenance = dict(plan_digest=digest, source_job=asdict(job), checkpoint_sha256=sha, name=name,
                      best_epoch=best['epoch'], prefix_sha256=_tensor_digest(prefix), data_fingerprint=formal['data_fingerprint'])
    return job, prefix, provenance, formal['files']


def _verify_vjp(device):
    # Positions 1 and 3 are silent but within the respective surrogate windows; the second row is PAD.
    vals = [-1.25, -.75, .75, 1.25, -1., 1.]
    dtype = torch.float64
    mask = torch.tensor([[True] * 6, [False] * 6], device=device)
    h = torch.tensor([.5], dtype=dtype, device=device)
    for gs_factor, ge_factor in ((1., 0.), (0., 1.), (1., 1.)):
        u = torch.tensor(vals * 2, dtype=dtype, device=device).reshape(1, 2, 6, 1).requires_grad_()
        theta = torch.tensor([1.], dtype=dtype, device=device, requires_grad=True)
        s, e = _HardPolar.apply(u, theta, theta, h, mask, 'signed')
        if not torch.equal(e, s.abs()) or s.flatten().tolist() != [-1., 0., 0., 1., 0., 0.] + [0.] * 6:
            raise AssertionError('Analytic fixture failed hard ties, signed/events fold or PAD')
        gs = torch.arange(1, 13, dtype=dtype, device=device).reshape_as(u) * gs_factor
        ge = torch.arange(12, 0, -1, dtype=dtype, device=device).reshape_as(u) * ge_factor
        if not gs_factor:
            cost = (e * ge).sum()
        elif not ge_factor:
            cost = (s * gs).sum()
        else:
            cost = (s * gs + e * ge).sum()
        du, dtheta = torch.autograd.grad(cost, (u, theta))
        wp = (1 - (u.detach() - 1).abs() / .5).clamp_min(0) / .5
        wn = (1 - (u.detach() + 1).abs() / .5).clamp_min(0) / .5
        positive = (wp * (gs + ge)).masked_fill(~mask[None, :, :, None], 0)
        negative = (wn * (ge - gs)).masked_fill(~mask[None, :, :, None], 0)
        if not torch.equal(du, positive - negative) or not torch.equal(dtheta, -(positive + negative).sum().reshape(1)):
            raise AssertionError('Dual-tail signed/events surrogate gradient does not match the analytic VJP')
    return True


def _rate_counts(info, raw, mask):
    # Diagnostics describe the raw signed quantizer independently of the consumer route.
    tokens = int(mask.sum())  # Model diagnostics expose token counts, before multiplying by width.
    ve = tokens * raw.shape[-1]
    p = (raw > 0).sum(dim=(1, 2, 3)).tolist()
    n = (raw < 0).sum(dim=(1, 2, 3)).tolist()
    events = [a+b for a, b in zip(p, n, strict=True)]
    deep_codes = info['deep']['codes']
    deep_events = info['deep']['event'].sum(dim=1).tolist()
    if (int(info['embed']['denominator']) != tokens or int(info['deep']['denominator']) != tokens
            or p != info['embed']['pos'].sum(dim=1).tolist() or n != info['embed']['neg'].sum(dim=1).tolist()
            or events != info['embed']['event'].sum(dim=1).tolist()
            or deep_codes.shape != raw.shape or deep_events != (deep_codes != 0).sum(dim=(1, 2, 3)).tolist()
            or torch.count_nonzero(raw[:, ~mask]).item() != 0
            or torch.count_nonzero(deep_codes[:, ~mask]).item() != 0):
        raise AssertionError('PE9 valid-token, event count or PAD audit failed')
    return dict(valid_tokens=tokens, denominator=ve, positive=p, negative=n, event=events, deep_event=deep_events)


def _preflight(jobs, data, source_job, prefix, device):
    same_tail = jobs['FS'].initial_suffix_state(data.vocab_size)
    if set(same_tail) != set(SUFFIX_STATE_NAMES):
        raise AssertionError('Expected the entire fresh canonical suffix')
    tail_sha = _tensor_digest(same_tail)
    x, m, y = (getattr(data.calibration, k).to(device) for k in ('tokens', 'mask', 'labels'))
    summary, all_codes, all_logits = {}, {}, {}
    for arm, job in jobs.items():
        model = job.model(data.vocab_size, suffix_state=same_tail)
        # Verify the default runner construction is equal to the explicitly shared path.
        automatic = job.model(data.vocab_size)
        state = model.state_dict()
        if _tensor_digest({k: state[k] for k in SUFFIX_STATE_NAMES}) != tail_sha:
            raise AssertionError('Reader reset did not copy the canonical shared state')
        if set(automatic.state_dict()) != set(state) or any(not torch.equal(t, state[k]) for k, t in automatic.state_dict().items()):
            raise AssertionError('Default runner construction differs from the explicitly matched model')
        del automatic
        if any(not torch.equal(state[k], prefix[k]) for k in PREFIX_STATE_NAMES):
            raise AssertionError('One arm did not receive the exact source prefix')
        model = model.to(device).eval()
        active = {name for name, p in model.named_parameters() if p.requires_grad}
        opt = {id(p) for group in model.optimizer_groups() for p in group['params']}
        names = set(dict(model.named_parameters()))
        expected = names - set(PREFIX_PARAMETER_NAMES) if arm[0] == 'F' else names
        actual = {name for name, p in model.named_parameters() if id(p) in opt}
        if active != expected or actual != expected or len(opt) != len(expected):
            raise AssertionError('PE9 prefix trainability and optimizer group membership differ')
        with torch.no_grad():
            raw, consume = model.prefix_outputs(x, m)
            signed, events = model.prefix_raw_events(x, m)
            logits, rate_loss, details = model(x, m, details=True)
            if (not torch.equal(raw, signed) or not torch.equal(events, raw.abs())
                    or not torch.equal(consume, raw if arm[1] == 'S' else events)
                    or not torch.equal(consume != 0, raw != 0)):
                raise AssertionError('Incorrect raw/events routing or changed initial event support')
            counts = _rate_counts(details, raw, m)
            if not all(counts['positive']) or not all(counts['negative']):
                raise AssertionError('Synthetic source smoke failed to exercise both tails in every slot')
            all_codes[arm], all_logits[arm] = raw.cpu(), logits.cpu()
            if arm[0] == 'F':
                probe = ProbeJob(source_job, prefix, 'signed' if arm[1] == 'S' else 'abs', job.seed).model(data.vocab_size)
                probe = probe.to(device).eval()
                expected_logits, expected_loss, old_details = probe(x, m, details=True)
                if (not torch.equal(expected_logits, logits) or not torch.equal(expected_loss, rate_loss)
                        or not torch.equal(old_details['deep']['event'], details['deep']['event'])):
                    raise AssertionError('Frozen PE9 arm does not reproduce the original PE4 forward')
                del probe
        logits, rate_loss = model(x, m)
        (F.cross_entropy(logits, y) + job.regularizer * rate_loss).backward()
        grad_names = []
        for name in PREFIX_PARAMETER_NAMES:
            g = dict(model.named_parameters())[name].grad
            if arm[0] == 'F':
                if g is not None:
                    raise AssertionError(f'{arm}: frozen prefix obtained a gradient')
            elif g is None or not g.isfinite().all() or not torch.count_nonzero(g).item():
                raise AssertionError(f'{arm}: unfrozen prefix gradient missing, nonfinite or all zero: {name}')
            else:
                grad_names.append(name)
        summary[arm] = dict(initial_counts=counts, prefix_with_grad=grad_names,
                            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                            total=sum(p.numel() for p in model.parameters()))
        del model
    if (any(not torch.equal(all_codes['FS'], c) for c in all_codes.values())
            or not torch.equal(all_logits['FS'], all_logits['US'])
            or not torch.equal(all_logits['FA'], all_logits['UA'])):
        raise AssertionError('Same representation differs at the same frozen/unfrozen starting point')
    return dict(raw_codes_identical=True, same_representation_logits_identical=True, frozen_PE4_forward_identical=True,
                suffix_sha256=tail_sha, analytic_vjp=_verify_vjp(device), arms=summary)


def _equal_tree(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_equal_tree(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_equal_tree(x, y) for x, y in zip(left, right, strict=True))
    return left == right


def _replay_check(control, resumed):
    fields = ('model', 'optimizer', 'rng', 'best', 'epoch', 'next_batch', 'completed_steps', 'accumulator', 'calibration',
              'params', 'complete')
    result = {name: _equal_tree(control[name], resumed[name]) for name in fields}
    a, b = ([{k: v for k, v in t.items() if k != 'elapsed_seconds'} for t in c['history']]
            for c in (control, resumed))
    result['history_excluding_timing'] = _equal_tree(a, b)
    if not all(result.values()):
        raise AssertionError(f'Interrupted UA did not reproduce uninterrupted control: {result}')
    return result


def require_complete(records, expected_steps, *, expected_cells):
    """Pure future evaluation gate: validate all required cells before any panel opening."""
    cells = tuple(expected_cells)
    if (expected_steps <= 0 or not cells or len(cells) != len(set(cells)) or set(records) != set(cells)
            or any((r.get('complete'), r.get('completed_steps'), r.get('next_batch'))
                   != (True, expected_steps, 0) or r.get('best') is None for r in records.values())):
        raise ValueError('Incomplete matrix; a panel must not be opened')


def _audit_after(job, data, record, prefix, device):
    require_complete({job.arm: record}, STEPS, expected_cells=(job.arm,))
    state = record['model']
    changes = {k: not torch.equal(prefix[k], state[k]) for k in PREFIX_PARAMETER_NAMES}
    needs_change = job.arm[0] == 'U'
    if (any(v != needs_change for v in changes.values())
            or not torch.equal(state['embed.quantizer.window'], prefix['embed.quantizer.window'])
            or torch.count_nonzero(state['token_embedding.weight'][0]).item()):
        raise AssertionError('Post-training freeze, frontier window or PAD check failed')
    original = job.model(data.vocab_size).to(device).eval()
    trained = job.model(data.vocab_size).to(device).eval()
    trained.load_state_dict(state)
    ids, mask = (getattr(data.calibration, k).to(device) for k in ('tokens', 'mask'))
    with torch.inference_mode():
        raw0, initial_events = original.prefix_raw_events(ids, mask)
        raw, final_events = trained.prefix_raw_events(ids, mask)
        _, _, info = trained(ids, mask, details=True)
        counts = _rate_counts(info, raw, mask)
        xors = (initial_events != final_events).sum(dim=(1, 2, 3)).tolist()
        if not needs_change and (any(xors) or not torch.equal(raw, raw0)):
            raise AssertionError('Frozen prefix output changed')
    return dict(steps=record['completed_steps'], params=record['params'], changed_prefix=changes,
                window_unchanged=True, pad_zero=True, counts=counts, activity_mask_xor=xors)


def _run(args, stop):
    deadline = None if args.minutes is None else time.monotonic() + args.minutes * 60
    stopped = lambda: stop.requested or (deadline is not None and time.monotonic() >= deadline)
    device = configure_device(args.device)
    source_job, prefix, provenance, sources = _read_source(args.source)
    data, fixture_sha = _fixtures(prefix['token_embedding.weight'].shape[0])
    jobs = {a: AdaptiveProbeJob(source_job=source_job, source_state=prefix, arm=a, seed=READER_SEED,
                                epochs=1, batch_size=BATCH, regularizer=.20) for a in ADAPTIVE_ARMS}
    directory = args.directory
    proof_file = directory / 'forced-pause.json'
    spec = dict(stage=STAGE, version=1, environment=recorded_environment(device), provenance=provenance,
                files={**sources, **file_hashes(FILES)}, fixture_sha256=fixture_sha, reader_seed=READER_SEED,
                synthetic={k: list(v) for k, v in SYNTHETIC.items()}, vocab_size=data.vocab_size, batch_size=BATCH,
                order=order_for_epoch(len(data.train.ids), READER_SEED, 0).tolist(), expected_steps=STEPS,
                cells=list(CELLS), holdout='not supported')
    run = freeze(directory / 'plan.json', spec)
    if stopped():
        return dict(status='paused_before_preflight', plan_digest=run)
    preflight = _preflight(jobs, data, source_job, prefix, device)
    freeze(directory / 'preflight.json', preflight)
    results, records = {}, {}

    def publish(status, **extra):
        doc = dict(status=status, plan_digest=run, completed=list(results), expected=list(CELLS),
                   results=results, proof=read_json(proof_file) if proof_file.exists() else None, **extra)
        atomic_json(directory / 'summary.json', doc)
        return {k: v for k, v in doc.items() if k != 'results'}

    for label in ('FS', 'FA', 'US', 'UA-control', 'UA'):
        if stopped():
            return publish('paused')
        job = jobs[label[:2]]
        path = directory / label
        if path.resolve() != path:
            raise ValueError('Cell output must not redirect to a separate run')
        identity = digest_object({'plan': run, 'cell': label})
        checkpoint = path / 'resume.pt'
        if label == 'UA' and not proof_file.exists():
            done = read_checkpoint(path, identity)['completed_steps'] if checkpoint.exists() else 0
            if done > 1:
                raise ValueError('UA progressed without a sealed first-step pause')
            if done == 0:
                train(job, data, path, identity, device, stop=stop, deadline=deadline, max_new_steps=1)
            if not checkpoint.exists():
                return publish('paused')
            cur = read_checkpoint(path, identity)
            if cur['completed_steps'] == 0 and stopped():
                return publish('paused')
            if (cur['completed_steps'], cur['epoch'], cur['next_batch'], cur['complete']) != (1, 0, 1, False):
                raise AssertionError('UA smoke must stop exactly after committing step one')
            freeze(proof_file, dict(plan_digest=run, identity=identity, completed_steps=1, next_batch_zero_based=1,
                                    checkpoint_sha256=_sha_file(checkpoint)['sha256']))
            return publish('forced_pause_UA_after_one_step')
        if label == 'UA':
            proof = read_json(proof_file)
            cur = read_checkpoint(path, identity)
            if (proof['plan_digest'] != run or proof['identity'] != identity or proof['completed_steps'] != 1
                    or proof['next_batch_zero_based'] != 1 or cur['completed_steps'] < 1):
                raise ValueError('UA pause proof is inconsistent')
            if cur['completed_steps'] == 1:
                if _sha_file(checkpoint)['sha256'] != proof['checkpoint_sha256']:
                    raise ValueError('The sealed first UA step has changed')
                if not args.resume:
                    return publish('forced_pause_UA_after_one_step')
            del cur
        outcome = train(job, data, path, identity, device, stop=stop, deadline=deadline)
        if outcome != 'complete' or stopped():
            return publish('paused')
        state = read_checkpoint(path, identity, complete=True)
        audit = _audit_after(job, data, state, prefix, device)
        result = dict(identity=identity, checkpoint_sha256=_sha_file(checkpoint)['sha256'], **audit)
        freeze(path / 'audit.json', result)
        results[label] = result
        records[label] = state
        print(f'{label}: four synthetic steps and frozen/unfrozen parameter checks passed', flush=True)
    require_complete({a: records[a] for a in ADAPTIVE_ARMS}, STEPS, expected_cells=ADAPTIVE_ARMS)
    return publish('smoke_complete', resume_check=_replay_check(records['UA-control'], records['UA']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('smoke', 'pause'):
        p = sub.add_parser(command)
        p.add_argument('--directory', type=Path, default=PROJECT / 'results/pe9-adaptive-smoke-v1')
        if command == 'pause':
            continue
        p.add_argument('--source', type=Path, default=PROJECT / 'results/pe-joint-v1')
        p.add_argument('--device', default='cuda')
        p.add_argument('--minutes', type=float)
        p.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    args.directory = args.directory.resolve(strict=args.command == 'pause')
    plan = args.directory / 'plan.json'
    if plan.exists() and read_json(plan).get('stage') != STAGE:
        parser.error('Choose a PE9 synthetic smoke directory, not a frozen run from another stage')
    if args.command == 'pause':
        request_pause(args.directory)
        return
    args.source = args.source.resolve(strict=True)
    if args.source.is_relative_to(args.directory) or args.directory.is_relative_to(args.source):
        parser.error('Output must be separate from the original source run')
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error('--minutes must be positive and finite')
    with single_writer(args.directory), stop_signals() as signal:
        result = _run(args, DirectoryStop(signal, args.directory, resume=args.resume))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
