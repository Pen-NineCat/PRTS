"""Internal-only PE8F training; admission is the caller's responsibility, with no CLI here."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from hashlib import sha256
import math
from pathlib import Path
import re
import time

import torch

from . import runner
from .audit import SITES, audit_model, exposure_checks
from .pilot import StageClock, digest_object, file_hashes, freeze, recorded_environment

STAGE = 'pe8-source-domain-formal'
SEEDS = tuple(range(10))
DOMAINS = ('sst2', 'amazon')
ARMS = {'MB': 'magnitude', 'SB': 'signed'}
CELLS = tuple((d, a) for d in DOMAINS for a in ARMS)
SIZES = {'train': 40000, 'valid': 4000, 'calibration': 768}
EPOCHS, BATCH_SIZE = 6, 64
TARGET = .20
FORMAL_FILES = ('.python-version', 'pyproject.toml', 'uv.lock',
                'PolarEncoder/Docs/Plans/PE8F_完整训练冻结方案.md',
                *(f'PolarEncoder/polarenc/{m}.py' for m in (
                    '__init__', 'model', 'data', 'runner', 'audit', 'pilot', 'source_domain_formal_data',
                    'source_domain_prepare', 'source_domain_formal', 'source_domain_gate', 'source_domain_analysis',
                    'adaptive_formal_gate', 'adaptive_probe_analysis')))
AUTH_DIGESTS = ('approval_sha256', 'prepared_digest', 'panel_commitment_sha256', 'holdout_protocol_sha256')
_RUN_FILES = ('.writer.lock', 'pause.request', 'plan.json', 'summary.json', 'clock.json',
              'authorization.json', 'active-session.json')
_SHA = re.compile(r'[0-9a-f]{64}')


def _positive(value, label):
    if type(value) not in (int, float) or not 0 < value <= 2**53:
        raise ValueError(f'{label} must be a positive finite number')


def _authorization(value):
    if type(value) is not dict or set(value) != {*AUTH_DIGESTS, 'revision', 'max_active_seconds'}:
        raise ValueError('Pass precisely the prevalidated PE8F authorization fields, not raw data or panel paths')
    for key in AUTH_DIGESTS:
        if type(value[key]) is not str or not _SHA.fullmatch(value[key]):
            raise ValueError(f'Authorization {key} must be a lowercase SHA-256')
    revision = value['revision']
    if type(revision) is not str or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', revision):
        raise ValueError('Authorization revision must be a short identifier, not a path')
    _positive(value['max_active_seconds'], 'max_active_seconds')
    return dict(value)


def _options(args):
    args = dict(args) if isinstance(args, Mapping) else vars(args)
    required = {'directory', 'prepared', 'device'}
    if not required <= args.keys() or args.keys() - required - {'minutes', 'resume'}:
        raise ValueError('PE8F accepts only directory, prepared, device, minutes and resume')
    opts = dict(minutes=None, resume=False) | args
    if type(opts['resume']) is not bool:
        raise ValueError('resume must be a boolean')
    if opts['minutes'] is not None:
        _positive(opts['minutes'], 'minutes')
    for key in ('directory', 'prepared'):
        opts[key] = Path(opts[key]).resolve()
    if opts['directory'].is_relative_to(opts['prepared']) or opts['prepared'].is_relative_to(opts['directory']):
        raise ValueError('Formal output must be separate from the read-only prepared directory')
    return opts


def _ordinary(path):
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f'Formal artifact must not redirect: {path.name}')
    return path


def _prepare_inputs(prepared, expected_digest, stopped):
    # Deliberately use only the checked encoded-cache reader, never a source preparer.
    from .source_domain_prepare import load_prepared
    return load_prepared(prepared, expected_digest, stopped=stopped)


def _order():
    for seed in SEEDS:
        shift = seed % len(CELLS)
        for domain, arm in CELLS[shift:] + CELLS[:shift]:
            yield seed, domain, arm


def _name(seed, domain, arm):
    return f'seed-{seed:02d}/{domain}/{arm}'


class _CPUJob(runner.Job):
    def model(self, vocab_size):
        # The shared runner seeds CPU RNG before this constructor and then transfers to the selected device.
        with torch.device('cpu'):
            return super().model(vocab_size)


def _job(seed, arm):
    return _CPUJob(seed=seed, regularizer=TARGET, embed=ARMS[arm], epochs=EPOCHS, batch_size=BATCH_SIZE)


def _raw_model(job, vocab_size):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(job.seed)
        return job.model(vocab_size)


def _tensor_sha(tensor):
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _state_digest(state):
    return digest_object({n: [list(t.shape), str(t.dtype), _tensor_sha(t)] for n, t in state.items()})


def _make_plan(opts, authorization, jobs, stopped):
    loaded = _prepare_inputs(opts['prepared'], authorization['prepared_digest'], stopped)
    if loaded is None or stopped():
        return None
    sources, prepared, prepared_digest = loaded
    vocab_size = prepared['vocab_size']
    # The prepared reader validates token/ID content, fingerprints, labels and split separation.
    if (prepared_digest != authorization['prepared_digest'] or set(sources) != set(DOMAINS)
            or any(s.vocab_size != vocab_size or s.vocab != sources[DOMAINS[0]].vocab
                   or any(len(getattr(s, split).labels) != n for split, n in SIZES.items())
                   for s in sources.values())):
        raise ValueError('Expected approved balanced PE8F splits and one shared vocabulary')
    files = file_hashes(FORMAL_FILES)
    if any(path in files and files[path] != digest for path, digest in prepared['files'].items()):
        raise ValueError('Current training stack differs from the approved prepared-input plan')
    device = runner.configure_device(opts['device'])
    matching = {}
    for seed in SEEDS:
        raw_hashes, params = {}, set()
        for domain, arm in CELLS:
            if stopped():
                return None
            name = _name(seed, domain, arm)
            with torch.no_grad():
                model = _raw_model(jobs[name], sources[domain].vocab_size)
                trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
                if not all(v.device.type == 'cpu' and v.dtype == torch.float32 for v in trainable.values()):
                    raise ValueError('PE8F requires raw CPU float32 trainable tensors')
                raw_hashes[name] = _state_digest(trainable)
                params.add(sum(v.numel() for v in trainable.values()))
        if len(set(raw_hashes.values())) != 1 or len(params) != 1:
            raise AssertionError(f'Seed {seed} four cells must start with identical CPU raw trainable tensors')
        matching[str(seed)] = dict(initial_parameter_digests=raw_hashes, params=params.pop(),
                                   order_sha256=[_tensor_sha(runner.order_for_epoch(SIZES['train'], seed, e))
                                                 for e in range(EPOCHS)])
    if len({row['params'] for row in matching.values()}) != 1:
        raise AssertionError('PE8F jobs have different trainable parameter budgets')
    batches = SIZES['train'] // BATCH_SIZE
    plan = dict(version=1, stage=STAGE, authorization=authorization, prepared_digest=prepared_digest,
                prepared=prepared, files=files, environment=recorded_environment(device),
                cells={n: asdict(job) for n, job in jobs.items()}, order=list(jobs), matching=matching,
                settings=dict(sizes=SIZES, epochs=EPOCHS, batch_size=BATCH_SIZE, batches_per_epoch=batches,
                              steps_per_cell=EPOCHS * batches, regularizer=TARGET, rate_target=TARGET,
                              adamw=dict(lr=3e-4, betas=[.9, .999], eps=1e-8, decay=.01,
                                         foreach=False, fused=False), gradient_clip=1., precision='fp32',
                              calibration='original classifier, per domain and arm, before the first update'),
                train_order='CPU randperm(seed * 1000003 + zero-based epoch), hashed positional indices',
                selection='Maximum internal valid correct; ties earliest; replay best and final',
                rate_rules=dict(range=[.17, .23], max_arm_gap=.03, min_tail=.005,
                                negative_fraction=[.10, .90], screen_within_domain_only=True),
                selected_accuracy_min=.55,
                external_evaluation='not accessible; authorization contains only opaque commitment digests')
    return plan, sources, device


def _cursor(record):
    batches = SIZES['train'] // BATCH_SIZE
    epoch, batch, steps = (record[k] for k in ('epoch', 'next_batch', 'completed_steps'))
    acc = record['accumulator']
    if (record['complete'] is not False or any(type(v) is not int for v in (epoch, batch, steps))
            or not 0 <= epoch < EPOCHS or not 0 <= batch <= batches or steps != epoch * batches + batch
            or len(record['history']) != epoch or (acc['steps'], acc['samples']) != (batch, batch * BATCH_SIZE)):
        raise ValueError('Paused checkpoint does not point to the next uncommitted batch')


def _completed_budget(record):
    batches, n = SIZES['train'] // BATCH_SIZE, SIZES['valid']
    history, best = record['history'], record['best']
    if (record['complete'] is not True or (record['epoch'], record['next_batch'], record['completed_steps'], len(history))
            != (EPOCHS, 0, EPOCHS * batches, EPOCHS)):
        raise ValueError('Complete checkpoint does not match the frozen epoch and step budget')
    for e, row in enumerate(history, 1):
        val = row['valid']
        if ((row['epoch'], row['train_steps'], row['train_samples'], row['lr'], val['n'])
                != (e, batches, SIZES['train'], 3e-4, n) or type(val['correct']) is not int
                or not 0 <= val['correct'] <= n or not math.isfinite(val['nll'])):
            raise ValueError('Checkpoint epoch history or selection counts do not match the frozen budget')
    picked = max(history, key=lambda row: (row['valid']['correct'], -row['epoch']))
    if best['epoch'] != picked['epoch'] or any(best[k] != picked['valid'][k] for k in ('correct', 'n', 'nll')):
        raise ValueError('Best checkpoint must use maximum internal correct count, ties earliest')
    return best, history[-1]['valid']


@torch.no_grad()
def _audit_cell(record, job, data, matching, device, stopped):
    best, final = _completed_budget(record)
    if record['params'] != matching['params']:
        raise ValueError('Checkpoint parameter budgets differ from the four paired raw models')
    model = _raw_model(job, data.vocab_size)
    original = model.state_dict()
    initial = {k: original[k].clone() for k in ('token_embedding.weight', 'head.weight')}
    calibration = record['calibration']
    denominator = int(data.calibration.mask.sum()) * job.width
    for site in SITES:
        c = calibration[site]
        if (c['denominator'] != denominator or any(len(c[k]) != job.steps for k in ('theta', 'window', 'rate'))
                or not all(math.isfinite(x) and x > 0 for k in ('theta', 'window') for x in c[k])
                or not all(0 <= x <= 1 for x in c['rate'])):
            raise ValueError(f'Invalid original {site} calibration stats')
    model = model.to(device)
    states = {}
    for label, weights, ref, epoch in (('best', best['model'], best, best['epoch']),
                                       ('final', record['model'], final, EPOCHS)):
        if stopped():
            return None
        if (weights.keys() != original.keys() or any(t.shape != original[k].shape or t.dtype != original[k].dtype
                                                   or not bool(t.isfinite().all()) for k, t in weights.items())):
            raise ValueError(f'Invalid {label} checkpoint tensor shape, dtype or values')
        if bool(weights['token_embedding.weight'][0].count_nonzero()):
            raise AssertionError(f'{label}: PAD embedding must remain zero')
        if any(torch.equal(weights[k], t) for k, t in initial.items()):
            raise AssertionError(f'{label}: token embedding and head must both have updated')
        for site, key in (('embed', 'embed.quantizer.window'), ('deep', 'deep.window')):
            if weights[key].tolist() != calibration[site]['window']:
                raise AssertionError(f'{label}: {site} proxy window differs from original calibration')
        model.load_state_dict(weights, strict=True)
        audit = audit_model(model, data.valid, job.batch_size, device, stopped)
        if audit is None:
            return None
        if ((audit['correct'], audit['n']) != (ref['correct'], ref['n'])
                or not math.isclose(audit['nll'], ref['nll'], rel_tol=0., abs_tol=1e-9)):
            raise AssertionError(f'{label} internal validation metrics do not replay')
        states[label] = dict(audit, params=record['params'], epoch=epoch, model_sha256=_state_digest(weights))
    return dict(completed_steps=record['completed_steps'], params=record['params'], calibration=calibration,
                history=record['history'], **states)


def _paired(seed, audits):
    """Screen within each domain; across domains retain descriptive per-slot rates and denominators."""
    out = {}
    for label in ('best', 'final'):
        rows = {d: {a: audits[_name(seed, d, a)]['audit'][label] for a in ARMS} for d in DOMAINS}
        issues = {d: exposure_checks(pair, baseline='MB', majority_correct=SIZES['valid']//2, check_learning=False)
                  for d, pair in rows.items()}
        ranges = {}
        for site in SITES:
            ranges[site] = {}
            for arm in ARMS:
                ranges[site][arm] = [
                    dict(min_rate=min(s['rate'] for s in slots), max_rate=max(s['rate'] for s in slots),
                         by_domain={d: {'rate': s['rate'], 'event': s['event'], 'denominator': s['denominator']}
                                    for d, s in zip(DOMAINS, slots, strict=True)})
                    for slots in zip(*(rows[d][arm]['sites'][site]['steps'] for d in DOMAINS), strict=True)]
        out[label] = dict(passes=not any(issues.values()), within_domain={d: dict(passes=not notes, issues=notes)
                                                                       for d, notes in issues.items()},
                          cross_domain_ranges=ranges)
        if label == 'best':
            # Threshold on counts avoids a floating-point border at exactly 55 percent.
            out['selected_accuracy'] = {d: {a: dict(correct=v['correct'], n=v['n'],
                                                    passes=20 * v['correct'] >= 11 * v['n'])
                                            for a, v in arms.items()}
                                        for d, arms in rows.items()}
    return out


def _hash_file(path, stopped):
    digest = sha256()
    with path.open('rb') as stream:
        while not stopped():
            chunk = stream.read(1024 * 1024)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)
    return None


def _check_artifact_order(directory, order):
    missing_audit = False
    for name in order:
        cell = directory / name
        ckpt, audit = (_ordinary(cell / p) for p in ('resume.pt', 'audit.json'))
        if (ckpt.exists() and missing_audit) or (audit.exists() and not ckpt.is_file()):
            raise ValueError('Existing cell artifacts violate frozen training order')
        missing_audit |= not audit.exists()


def _run_matrix(directory, plan, plan_digest, jobs, sources, device, stop, deadline, clock, stopped, previous, publish):
    _check_artifact_order(directory, plan['order'])
    audited, pairs = {}, {}
    for seed, domain, arm in _order():
        if stopped():
            break
        name = _name(seed, domain, arm)
        job, data = jobs[name], sources[domain]
        cell, identity = directory / name, digest_object({'plan': plan_digest, 'cell': name})
        ckpt, audit_path = cell / 'resume.pt', cell / 'audit.json'
        if audit_path.exists():
            checksum = _hash_file(ckpt, stopped)
            if checksum is None:
                break
            saved = runner.read_json(audit_path)
            if (saved['identity'] != identity or saved['checkpoint_sha256'] != checksum
                    or saved['audit_digest'] != digest_object(saved['audit'])):
                raise ValueError(f'Checkpoint or audit changed: {name}')
            for field in ('checkpoint_sha256', 'audit_digest'):
                known = previous.get(field, {})
                if name in known and known[name] != saved[field]:
                    raise ValueError(f'Audited {field} no longer matches the published summary: {name}')
        else:
            if name in previous.get('checkpoint_sha256', {}):
                raise ValueError(f'Published audit is missing: {name}')
            if ckpt.exists():
                state = runner.read_checkpoint(cell, identity)
                if state['complete'] is not True:
                    _cursor(state)
                del state
            _ordinary(cell / '.writer.lock')
            outcome = runner.train(job, data, cell, identity, device, stop=stop, deadline=deadline,
                                   checkpoint_every=128, on_checkpoint=clock.flush)
            if outcome not in ('complete', 'paused'):
                raise ValueError(f'Unexpected runner status for {name}: {outcome!r}')
            if outcome == 'paused' or stopped():
                break
            record = runner.read_checkpoint(cell, identity, complete=True)
            audit = _audit_cell(record, job, data, plan['matching'][str(seed)], device, stopped)
            del record
            if audit is None or stopped():
                break
            checksum = _hash_file(ckpt, stopped)
            if checksum is None:
                break
            saved = dict(identity=identity, checkpoint_sha256=checksum, audit_digest=digest_object(audit), audit=audit)
            freeze(audit_path, saved)
            clock.flush()
        audited[name] = saved
        if all(_name(seed, d, a) in audited for d, a in CELLS):
            pairs[str(seed)] = _paired(seed, audited)
    return publish(audited, pairs, finished=len(audited) == len(jobs))


def _existing(directory):
    """Reject unclean and foreign outputs even before acquiring/creating a writer lock."""
    paths = {n: _ordinary(directory / n) for n in _RUN_FILES}
    if paths['active-session.json'].exists():
        raise ValueError('Unclean formal exit left active time unaccounted; independent review required')
    plan = runner.read_json(paths['plan.json']) if paths['plan.json'].exists() else None
    if plan is not None and plan.get('stage') != STAGE:
        raise ValueError('Choose a separate PE8F results directory, never an old stage')
    allowed = set(paths) if plan is not None else set(paths) - {'pause.request'}
    if plan is not None:
        allowed.update(f'seed-{seed:02d}' for seed in SEEDS)
    if directory.exists() and any(p.name not in allowed for p in directory.iterdir()):
        raise ValueError('PE8F output contains unexpected experiment artifacts')
    return paths, plan


def train_matrix(args, stop, *, authorization):
    """Train/resume PE8F from the approved encoded cache. The gate must authenticate authorization.

    Only digests of the approval and holdout commitments cross this boundary. ``args`` has
    ``directory``, ``prepared``, ``device`` and optional ``minutes`` and ``resume``; ``stop``
    is a runner.Stop-like flag. ``resume`` clears only the manual pause request, never budget
    exhaustion, a failed audit, or the marker left by an unclean termination.
    """
    auth, opts = _authorization(authorization), _options(args)
    if not hasattr(stop, 'requested'):
        raise ValueError('Expected a Stop-like signal flag')
    directory, budget = opts['directory'], auth['max_active_seconds']
    _existing(directory)
    with runner.single_writer(directory):
        paths, old_plan = _existing(directory)
        previous = runner.read_json(paths['summary.json']) if paths['summary.json'].exists() else {}
        plan_digest = digest_object(old_plan) if old_plan is not None else None
        if old_plan is not None and old_plan.get('authorization') != auth:
            raise ValueError('PE8F plan belongs to a different authorization')
        bound = paths['authorization.json']
        if bound.exists() and runner.read_json(bound) != auth:
            raise ValueError('PE8F output is already bound to a different authorization')
        if (old_plan is not None or previous) and not (paths['clock.json'].is_file() and bound.is_file()):
            raise ValueError('Missing active-time ledger or authorization binding for existing PE8F run')
        if previous.get('plan_digest') not in (None, plan_digest):
            raise ValueError('Summary does not match the formal plan')
        if previous.get('status') == 'blocked_audit_or_training_error':
            raise ValueError('Previous formal integrity/training error requires independent review')
        clock = StageClock(directory)
        if (type(clock.base) not in (float, int) or not 0 <= clock.base <= 2**53
                or previous.get('active_seconds', 0) > clock.base):
            raise ValueError('Invalid or rolled-back formal active-time ledger')
        jobs = {_name(s, d, a): _job(s, a) for s, d, a in _order()}
        if previous.get('status') == 'internal_training_complete':
            # Idempotent status only; external evaluation must independently verify artifacts.
            if (plan_digest is None or previous.get('plan_digest') != plan_digest
                    or previous.get('complete_cells') != len(jobs)
                    or any(set(previous[k]) != set(jobs) for k in ('checkpoint_sha256', 'audit_digest'))):
                raise ValueError('Completed summary does not match the frozen matrix')
            return previous
        stop = runner.DirectoryStop(stop, directory, resume=opts['resume'])
        deadline = clock.deadline(budget, opts['minutes'])
        session = paths['active-session.json']
        runner.atomic_json(session, dict(approval_sha256=auth['approval_sha256'], prior_active_seconds=clock.base))

        def stopped():
            return stop.requested or time.monotonic() >= deadline

        def publish(audited=None, pairs=None, *, finished=False, failed=False):
            active = clock.active
            if failed:
                status = 'blocked_audit_or_training_error'
            elif active >= budget or previous.get('status') == 'paused_budget_exhausted':
                status = 'paused_budget_exhausted'
            elif finished:
                status = 'internal_training_complete'
            elif stop.requested:
                status = 'paused_user_requested'
            else:
                status = 'paused_time_slice'
            old_checks, old_audits, old_pairs = (previous.get(k, {}) for k in
                                                 ('checkpoint_sha256', 'audit_digest', 'pair_audits'))
            audited, pairs = audited or {}, pairs or {}
            checksums = old_checks | {n: v['checkpoint_sha256'] for n, v in audited.items()}
            hashes = old_audits | {n: v['audit_digest'] for n, v in audited.items()}
            pair_audits = old_pairs | pairs
            if finished and (set(audited) != set(jobs) or set(pairs) != {str(s) for s in SEEDS}):
                raise AssertionError('Internal completion requires both model audits for the entire matrix')
            out = dict(status=status, plan_digest=plan_digest, active_seconds=active, max_active_seconds=budget,
                       total_cells=len(jobs), complete_cells=len(checksums), checkpoint_sha256=checksums,
                       audit_digest=hashes, pair_audits=pair_audits, external_evaluation_performed=False)
            if finished:
                out['selected_rate_exposure_passes'] = all(p['best']['passes'] for p in pairs.values())
                out['selected_accuracy_readable'] = all(a['passes'] for p in pairs.values()
                                                        for arms in p['selected_accuracy'].values() for a in arms.values())
            clock.flush()
            runner.atomic_json(paths['summary.json'], out)
            return out

        try:
            freeze(bound, auth)
            if stopped() or previous.get('status') == 'paused_budget_exhausted':
                result = publish()
            else:
                inputs = _make_plan(opts, auth, jobs, stopped)
                if inputs is None or stopped():
                    result = publish()
                else:
                    plan, sources, device = inputs
                    clock.flush()
                    plan_digest = freeze(paths['plan.json'], plan)
                    result = _run_matrix(directory, plan, plan_digest, jobs, sources, device, stop, deadline,
                                         clock, stopped, previous, publish)
        except Exception:
            publish(failed=True)
            session.unlink()
            raise
        else:
            clock.flush()
            session.unlink()
            return result
