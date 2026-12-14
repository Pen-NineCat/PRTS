"""PE9 internal-only formal training. Admission is the caller's responsibility."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time

import torch
from torch import nn

from .adaptive_probe_model import (ADAPTIVE_ARMS, PREFIX_PARAMETER_NAMES, PREFIX_STATE_NAMES,
                                   PREFIX_WINDOW_NAME, SUFFIX_STATE_NAMES, AdaptiveProbeJob)
from .data import prepare
from .frozen_probe import SOURCE_DIGEST
from .holdout import _read_formal, _verified_checkpoint
from .pilot import StageClock, cell_config, digest_object, file_hashes, freeze, recorded_environment
from .runner import (DirectoryStop, atomic_json, configure_device, order_for_epoch, read_checkpoint,
                     read_json, single_writer, train)

STAGE = 'pe9-adaptive-formal'
SOURCE_SEEDS = tuple(range(10))
BATCH_SIZE, EPOCHS, BATCHES, TRAIN_ROWS, VALID_ROWS = 64, 6, 948, 60612, 6737
VOCAB_SIZE = 13759
PARAMS = {'F': 150022, 'U': 1985418}
TARGET = .20
PAIRS = (('US', 'FS'), ('UA', 'FA'), ('FA', 'FS'), ('UA', 'US'))
SMOKE_DIGEST = '67a0fc122ba3ba82782e3e066d0bc09a18fcc019b01760fffa954d0f1fe07f5c'
SMOKE_PINS = {
    'summary.json': '381ea187dd34193c25a3c40cac0603cf90389e4d0bf5b8805d9a532a96af63d1',
    'preflight.json': '29cf8c62409055f8691e6b4aa0c4ef060985b71cadf9ceaceabb631d614d83fc',
    'forced-pause.json': 'dc93a396e50e4e5b048b4e76e934bd6c390fece172c674f21fed9770bf23d84c',
}
SHARED_SMOKE_FILES = ('.python-version', 'pyproject.toml', 'uv.lock',
                      *(f'PolarEncoder/polarenc/{m}.py' for m in
                        ('model', 'runner', 'adaptive_probe_model', 'frozen_probe_model')))
FORMAL_FILES = (*SHARED_SMOKE_FILES, 'PolarEncoder/Docs/Plans/PE9_同起点冻结解冻方案.md',
                'PolarEncoder/Docs/Plans/PE9_正式锁定和交接.md',
                *(f'PolarEncoder/polarenc/{m}.py' for m in
                  ('adaptive_formal', 'adaptive_formal_gate', 'adaptive_probe_analysis', 'adaptive_formal_verify')))
AUTH_DIGESTS = ('panel_commitment_sha256', 'holdout_protocol_sha256', 'authorization_sha256',
                'source_plan_digest', 'smoke_plan_digest')
_SHA = re.compile('[0-9a-f]{64}')


def _authorization(value):
    if type(value) is not dict or set(value) != {*AUTH_DIGESTS, 'revision', 'max_active_seconds'}:
        raise ValueError('Pass only the prevalidated PE9 authorization fields, never panel data or paths')
    for key in AUTH_DIGESTS:
        if type(value[key]) is not str or not _SHA.fullmatch(value[key]):
            raise ValueError(f'Authorization field {key} must be a lowercase SHA-256')
    revision = value['revision']
    if type(revision) is not str or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9._-]{0,79}', revision):
        raise ValueError('Authorization revision must be a short identifier, not a path')
    _positive_number(value['max_active_seconds'], 'max_active_seconds')
    if value['source_plan_digest'] != SOURCE_DIGEST or value['smoke_plan_digest'] != SMOKE_DIGEST:
        raise ValueError('Authorization does not name the original joined source and PE9 smoke v2')
    return dict(value)


def _positive_number(number, key):
    if type(number) not in (int, float) or not (0 < number <= 2**53) or not math.isfinite(number):
        raise ValueError(f'{key} must be a positive finite number')


def _options(args):
    values = dict(args) if isinstance(args, Mapping) else vars(args)
    required = {'directory', 'source', 'smoke', 'train', 'device'}
    if not required <= values.keys() or values.keys() - required - {'minutes', 'resume'}:
        raise ValueError('PE9 accepts only directory, source, smoke, train, device, minutes and resume')
    opts = dict(minutes=None, resume=False) | values
    if type(opts['resume']) is not bool:
        raise ValueError('resume must be a boolean')
    if opts['minutes'] is not None:
        _positive_number(opts['minutes'], 'minutes')
    for name in ('directory', 'source', 'smoke', 'train'):
        opts[name] = Path(opts[name]).resolve()
    root = opts['directory']
    if any(root.is_relative_to(opts[k]) or opts[k].is_relative_to(root) for k in ('source', 'smoke', 'train')):
        raise ValueError('Formal output must be separate from source, smoke and training inputs')
    if opts['train'].name != 'train.tsv':
        raise ValueError('PE9 can only consume the original official SST-2 train.tsv')
    return opts


def _ordinary(path):
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f'Experiment artifact must not redirect: {path}')
    return path


def _sha_file(path):
    h = sha256()
    with _ordinary(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _tensor_digest(state):
    return digest_object({name: [list(t.shape), str(t.dtype), sha256(t.detach().cpu().numpy().tobytes()).hexdigest()]
                          for name, t in state.items()})


def _sealed_json(path, expected_sha):
    raw = _ordinary(path).read_bytes()
    if sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f'Approved PE9 smoke v2 artifact changed: {path.name}')
    return json.loads(raw)


def _smoke_inputs(directory, authorization, environment, files):
    plan = read_json(_ordinary(directory / 'plan.json'))
    digest = digest_object(plan)
    if (digest != authorization['smoke_plan_digest'] or plan.get('stage') != 'pe9-adaptive-smoke'
            or plan.get('environment') != environment):
        raise ValueError('PE9 requires the approved smoke v2 plan and its same runtime/device')
    shared = {k: files[k] for k in SHARED_SMOKE_FILES}
    if any(plan['files'].get(k) != h for k, h in shared.items()):
        raise ValueError('The PE9 model/shared runner stack differs from smoke v2')
    summary, preflight, proof = (_sealed_json(directory / name, SMOKE_PINS[name])
                                 for name in ('summary.json', 'preflight.json', 'forced-pause.json'))
    cells = (*ADAPTIVE_ARMS, 'UA-control')
    replay_fields = {'accumulator', 'best', 'calibration', 'complete', 'completed_steps', 'epoch',
                     'history_excluding_timing', 'model', 'next_batch', 'optimizer', 'params', 'rng'}
    if (summary['status'] != 'smoke_complete' or summary['plan_digest'] != digest
            or summary['expected'] != list(cells) or summary['completed'] != ['FS', 'FA', 'US', 'UA-control', 'UA']
            or set(summary['results']) != set(cells) or set(summary['resume_check']) != replay_fields
            or not all(x is True for x in summary['resume_check'].values()) or summary['proof'] != proof
            or proof['plan_digest'] != digest or proof['completed_steps'] != 1 or proof['next_batch_zero_based'] != 1
            or proof['identity'] != summary['results']['UA']['identity']
            or not all(preflight.get(k) is True for k in ('analytic_vjp', 'frozen_PE4_forward_identical',
                                                         'raw_codes_identical', 'same_representation_logits_identical'))):
        raise ValueError('PE9 smoke v2 completion, preflight or exact UA resume proof failed')
    for arm, row in summary['results'].items():
        expected = arm.startswith('U')
        if (row['identity'] != digest_object({'plan': digest, 'cell': arm}) or row['steps'] != 4
                or row['params'] != PARAMS[arm[0]] or row['pad_zero'] is not True
                or row['window_unchanged'] is not True or row['changed_prefix'] != dict.fromkeys(PREFIX_PARAMETER_NAMES, expected)
                or not _SHA.fullmatch(row['checkpoint_sha256'])):
            raise ValueError(f'PE9 smoke v2 arm did not pass: {arm}')
    provenance = plan['provenance']
    return dict(plan_digest=digest, sealed_artifact_sha256=dict(SMOKE_PINS), environment_digest=digest_object(environment),
                shared_files=shared, source_seed_zero=provenance, seed_zero_suffix_sha256=preflight['suffix_sha256'],
                scope='current model and shared runner only')


def _order():
    for seed in SOURCE_SEEDS:
        shift = seed % len(ADAPTIVE_ARMS)
        for arm in ADAPTIVE_ARMS[shift:] + ADAPTIVE_ARMS[:shift]:
            yield seed, arm


def _name(seed, arm):
    return f'seed-{seed:02d}/{arm}'


def _completed_budget(record, n_valid, n_train, *, epochs=EPOCHS, batches=BATCHES):
    history = record['history']
    best = record['best']
    if (record['complete'] is not True or (record['epoch'], record['next_batch'], record['completed_steps'], len(history))
            != (epochs, 0, epochs * batches, epochs)):
        raise ValueError('Expected a complete six-epoch checkpoint with the frozen update budget')
    for epoch, row in enumerate(history, start=1):
        val = row['valid']
        if ((row['epoch'], row['train_steps'], row['train_samples'], row['lr'], val['n'])
                != (epoch, batches, n_train, 3e-4, n_valid) or type(val['correct']) is not int
                or not 0 <= val['correct'] <= n_valid or not math.isfinite(val['nll'])):
            raise ValueError('Invalid epoch history or validation budget in checkpoint')
    selected = max(history, key=lambda row: (row['valid']['correct'], -row['epoch']))
    if (best['epoch'], best['correct'], best['n']) != (selected['epoch'], selected['valid']['correct'], n_valid):
        raise ValueError('Best checkpoint was not selected by maximum internal correct count, ties earliest')
    return best, history[-1]['valid']


def _source_prefix(best_state, source_job, vocab_size):
    names = {k for k in best_state if k.startswith(('token_embedding.', 'position_embedding.', 'embed.'))}
    if names != set(PREFIX_STATE_NAMES):
        raise ValueError('Original SB best checkpoint has a different prefix partition')
    steps, width = source_job.steps, source_job.width
    shapes = ((vocab_size, width), (source_job.max_len, width), (steps * width, width),
              (steps * width,), (steps,), (steps,))
    prefix = {k: best_state[k].detach().cpu().clone() for k in PREFIX_STATE_NAMES}
    if (any(t.shape != shape or t.dtype != torch.float32 or not bool(t.isfinite().all())
            for t, shape in zip(prefix.values(), shapes, strict=True))
            or not bool((prefix[PREFIX_WINDOW_NAME] > 0).all())
            or bool(prefix['token_embedding.weight'][0].count_nonzero())):
        raise ValueError('Original SB best prefix has invalid tensor shape, precision, window or PAD row')
    return prefix


def _order_digests(n, seed):
    return [_tensor_digest({'indices': order_for_epoch(n, seed, epoch)}) for epoch in range(EPOCHS)]


def _prepare_plan(opts, authorization, stopped):
    device = configure_device(opts['device'])
    environment = recorded_environment(device)
    files = file_hashes(FORMAL_FILES)
    smoke = _smoke_inputs(opts['smoke'], authorization, environment, files)
    source = opts['source']
    for f in ('plan.json', 'summary.json'):
        _ordinary(source / f)
    formal, digest, matrix, hashes, _, gates = _read_formal(source)
    if digest != authorization['source_plan_digest'] or len(matrix) != 50 or gates.get('pe2') is not True:
        raise ValueError('PE9 requires the complete, audited, original PE2/PE3 joined source')
    if stopped():
        return None
    data = prepare(opts['train'], stage='formal')
    if (formal['data_fingerprint'] != data.fingerprint or formal['data'] != data.metadata
            or data.vocab_size != VOCAB_SIZE or (len(data.train.labels), len(data.valid.labels)) != (TRAIN_ROWS, VALID_ROWS)
            or math.ceil(len(data.train.labels) / BATCH_SIZE) != BATCHES):
        raise ValueError('Official internal train/validation/calibration split and vocabulary must equal the old plan')
    if any(formal['files'].get(k, files[k]) != files[k] for k in files):
        raise ValueError('Original source code or environment locks differ from formal runtime files')
    seeds = {j.seed: j for j in matrix if (j.regularizer, j.embed, j.deep) == (.20, 'signed', 'binary')}
    if set(seeds) != set(SOURCE_SEEDS):
        raise ValueError('Required all ten original fr20 signed-binary seed checkpoints')
    sources, provenance, matching = {}, {}, {}
    for seed, source_job in seeds.items():
        if stopped():
            return None
        name = cell_config(source_job)
        job_dict = asdict(source_job)
        identity = digest_object({'plan': digest, 'cell': job_dict})
        record = _verified_checkpoint(source / name, identity, hashes[name])
        best, _ = _completed_budget(record, VALID_ROWS, TRAIN_ROWS)
        prefix = _source_prefix(best['model'], source_job, data.vocab_size)
        row = dict(source_job=job_dict, source_seed=seed, plan_digest=digest, name=name,
                   checkpoint_sha256=hashes[name], best_epoch=best['epoch'], best_correct=best['correct'],
                   prefix_sha256=_tensor_digest(prefix), data_fingerprint=data.fingerprint)
        reference = smoke['source_seed_zero']
        if seed == 0 and any(row.get(k) != value for k, value in reference.items()):
            raise ValueError('PE9 smoke v2 seed-zero source does not match the formal source')
        provenance[str(seed)] = row
        sources[seed] = (source_job, prefix)
        job = AdaptiveProbeJob(source_job, prefix, 'FS', 4200 + seed)
        matching[str(seed)] = dict(initial_suffix_sha256=_tensor_digest(job.initial_suffix_state(data.vocab_size)),
                                   order_sha256=_order_digests(TRAIN_ROWS, job.seed))
        if seed == 0 and matching[str(seed)]['initial_suffix_sha256'] != smoke['seed_zero_suffix_sha256']:
            raise ValueError('PE9 seed-zero CPU downstream reset differs from its approved smoke')
        del record, best
    order = list(_order())
    plan = dict(version=1, stage=STAGE, authorization=authorization, smoke=smoke,
                source=dict(plan_digest=digest, summary_sha256=_sha_file(source / 'summary.json'),
                            files=formal['files'], environment=formal['environment'], cells=provenance),
                files=files, environment=environment, data_fingerprint=data.fingerprint, data=data.metadata,
                order=[_name(s, a) for s, a in order], matching=matching,
                cells={_name(s, a): dict(source_seed=s, arm=a, seed=4200 + s) for s, a in order},
                train_order='CPU randperm(seed * 1000003 + zero-based epoch), SHA-256 of positional indices',
                settings=dict(epochs=EPOCHS, batch_size=BATCH_SIZE, batches_per_epoch=BATCHES, drop_last=False,
                              lr=3e-4, betas=[.9, .999], eps=1e-8, weight_decay=.01, clip=1., regularizer=.20,
                              precision='fp32', rate_target=TARGET, deep_theta=.4, deep_window=.25),
                selection='Max internal correct, earliest tie; both selected and final checkpoints audited',
                rate_rules=dict(range=[.17, .23], max_arm_gap=.03, min_tail=.005, negative_fraction=[.10, .90]),
                external_evaluation='not implemented; no panel material accepted')
    return plan, data, sources, device


@dataclass(frozen=True)
class _PairedJob(AdaptiveProbeJob):
    suffix_state: Mapping = field(default_factory=dict, compare=False, repr=False, kw_only=True)

    def model(self, vocab_size):
        return super().model(vocab_size, suffix_state=self.suffix_state)


def _pair_jobs(seed, source, vocab_size):
    source_job, prefix = source
    shared_args = dict(source_job=source_job, source_state=prefix, seed=4200 + seed,
                       epochs=EPOCHS, batch_size=BATCH_SIZE, regularizer=.20)
    suffix = AdaptiveProbeJob(arm='FS', **shared_args).initial_suffix_state(vocab_size)
    return {a: _PairedJob(arm=a, suffix_state=suffix, **shared_args) for a in ADAPTIVE_ARMS}


def _check_optimizer(model, arm):
    named = dict(model.named_parameters())
    expected = set(named) if arm.startswith('U') else set(named) - set(PREFIX_PARAMETER_NAMES)
    trainable = {k for k, v in named.items() if v.requires_grad}
    groups = model.optimizer_groups()
    decay_ids = {id(layer.weight) for layer in model.modules() if isinstance(layer, (nn.Linear, nn.Embedding))}
    expected_ids = {id(named[k]) for k in expected}
    got = [id(p) for entry in groups for p in entry['params']]
    if (trainable != expected or set(got) != expected_ids or len(got) != len(expected_ids)
            or any(entry['weight_decay'] != (.01 if id(p) in decay_ids else 0.)
                   for entry in groups for p in entry['params'])
            or sum(named[k].numel() for k in expected) != PARAMS[arm[0]]
            or sum(p.numel() for p in named.values()) != PARAMS['U']):
        raise AssertionError(f'{arm} trainability, optimizer membership/decay or parameter count mismatch')
    return sorted(trainable)


class _Counts:
    fields = ('pos', 'neg', 'event', 'near_pos', 'near_neg')

    def __init__(self, steps, width):
        self.steps, self.width = steps, width
        self.tokens = 0
        self.sites = {site: {k: [0] * steps for k in self.fields} for site in ('embed', 'deep')}
        self.xor = [0] * steps

    def add(self, details, mask, original):
        valid_tokens = int(mask.sum())
        self.tokens += valid_tokens
        for site, old in self.sites.items():
            info = details[site]
            raw = info['codes']
            if (int(info['denominator']) != valid_tokens or raw.shape != (self.steps, *mask.shape, self.width)
                    or bool(raw[:, ~mask].count_nonzero()) or not bool(((raw == 0) | (raw == 1) |
                                                          ((raw == -1) & (site == 'embed'))).all())):
                raise AssertionError(f'{site} definition of event, denominator or PAD failed')
            columns = torch.stack([info[k].sum(dim=1) for k in self.fields]).tolist()
            if (columns[0] != (raw == 1).sum(dim=(1, 2, 3)).tolist()
                    or columns[1] != (raw == -1).sum(dim=(1, 2, 3)).tolist()
                    or columns[2] != [p + n for p, n in zip(*columns[:2], strict=True)]):
                raise AssertionError(f'{site} diagnostics disagree with actual codes')
            for key, counts in zip(self.fields, columns, strict=True):
                old[key] = [a + b for a, b in zip(old[key], counts, strict=True)]
        xors = (details['embed']['codes'].ne(0) != original.ne(0)).sum(dim=(1, 2, 3)).tolist()
        self.xor = [a + b for a, b in zip(self.xor, xors, strict=True)]

    def report(self, model):
        if self.tokens == 0:
            raise ValueError('Formal quantizer audit requires valid tokens')
        denom = self.width * self.tokens
        sites = {}
        for site, counts in self.sites.items():
            q = model.embed.quantizer if site == 'embed' else model.deep
            rates = [event / denom for event in counts['event']]
            sites[site] = dict(**counts, rates=rates, target_multiples=[r / TARGET for r in rates],
                               theta=q.theta.tolist(), window=q.window.tolist(),
                               proxy_coverage={k: [n / denom for n in counts[k]] for k in ('near_pos', 'near_neg')},
                               events_per_valid_token=sum(counts['event']) / self.tokens)
        for site in sites.values():
            site['aggregate_target_multiple'] = site['events_per_valid_token'] / (self.steps * self.width * TARGET)
        both = sum(s['events_per_valid_token'] for s in sites.values())
        return dict(valid_tokens=self.tokens, denominator_per_slot=denom, sites=sites,
                    both_events_per_valid_token=both, both_target_multiple=both / (2 * self.steps * self.width * TARGET),
                    activity_mask_xor=self.xor, activity_mask_xor_rate=[x / denom for x in self.xor])


@torch.inference_mode()
def _preflight(jobs, data, device, stopped):
    models, active = {}, {}
    for arm, job in jobs.items():
        if stopped():
            return None
        model = job.model(data.vocab_size)
        state = model.state_dict()
        expected = dict(job.source_state) | dict(job.suffix_state)
        if state.keys() != expected.keys() or any(not torch.equal(t, expected[k]) for k, t in state.items()):
            raise AssertionError('Paired initialization did not copy the exact source prefix and shared fresh suffix')
        active[arm] = _check_optimizer(model, arm)
        models[arm] = model.to(device).eval()
    totals = {a: _Counts(jobs[a].source_job.steps, jobs[a].source_job.width) for a in jobs}
    for start in range(0, len(data.calibration.labels), BATCH_SIZE):
        if stopped():
            return None
        rows = slice(start, start + BATCH_SIZE)
        x, mask = data.calibration.tokens[rows].to(device), data.calibration.mask[rows].to(device)
        logits = {}
        original, events = models['FS'].prefix_raw_events(x, mask)
        if not torch.equal(original.abs(), events):
            raise AssertionError('Native signed events must equal absolute hard codes')
        for arm, model in models.items():
            if stopped():
                return None
            raw, consume = model.prefix_outputs(x, mask)
            out, _, details = model(x, mask, details=True)
            if (not torch.equal(raw, original) or not torch.equal(details['embed']['codes'], raw)
                    or not torch.equal(consume, raw if arm.endswith('S') else events)
                    or not bool(out.isfinite().all())):
                raise AssertionError('PE9 initial raw/consumer codes or finite logits failed')
            totals[arm].add(details, mask, original)
            logits[arm] = out
        if not torch.equal(logits['FS'], logits['US']) or not torch.equal(logits['FA'], logits['UA']):
            raise AssertionError('PE9 same-representation frozen/unfrozen logits must be exactly equal at initialization')
    counts = {a: totals[a].report(model) for a, model in models.items()}
    if any(0 in counts['FS']['sites']['embed'][tail] for tail in ('pos', 'neg')):
        raise AssertionError('The common training calibration IDs must exercise both source tails in every slot')
    return dict(exact_initial_tensor_copy=True, raw_and_support_identical=True, same_representation_logits_identical=True,
                initial_suffix_sha256=_tensor_digest(jobs['FS'].suffix_state), trainable_names=active, counts=counts,
                order_sha256=_order_digests(len(data.train.labels), jobs['FS'].seed))


def _state_invariants(state, job):
    expected = dict(job.source_state) | dict(job.suffix_state)
    if (state.keys() != expected.keys() or any(t.dtype != expected[k].dtype or t.shape != expected[k].shape
                                               or not bool(t.isfinite().all()) for k, t in state.items())):
        raise ValueError('Checkpoint tensors differ from PE9 state specification or are nonfinite')
    changes = {k: not torch.equal(job.source_state[k], state[k]) for k in PREFIX_PARAMETER_NAMES}
    if (any(changed != job.arm.startswith('U') for changed in changes.values())
            or not torch.equal(state[PREFIX_WINDOW_NAME], job.source_state[PREFIX_WINDOW_NAME])
            or not torch.equal(state['deep.window'], job.suffix_state['deep.window'])
            or bool(state['token_embedding.weight'][0].count_nonzero())):
        raise AssertionError('PE9 learned/frozen prefix, fixed windows or zero PAD row check failed')
    return changes


@torch.inference_mode()
def _audit_cell(record, job, data, device, stopped):
    n_valid = len(data.valid.labels)
    best, final = _completed_budget(record, n_valid, len(data.train.labels), epochs=EPOCHS, batches=BATCHES)
    if record['params'] != PARAMS[job.arm[0]]:
        raise ValueError('Completed parameter count differs from frozen PE9 protocol')
    source = job.model(data.vocab_size).to(device).eval()
    model = job.model(data.vocab_size).to(device).eval()
    states = {}
    for label, weights, expected, epoch in (('best', best['model'], best, best['epoch']),
                                             ('final', record['model'], final, EPOCHS)):
        if stopped():
            return None
        changes = _state_invariants(weights, job)
        model.load_state_dict(weights, strict=True)
        assert model.training is False
        counts = _Counts(job.source_job.steps, job.source_job.width)
        valid_correct = 0
        for start in range(0, n_valid, BATCH_SIZE):
            if stopped():
                return None
            rows = slice(start, start + BATCH_SIZE)
            ids, mask, labels = (getattr(data.valid, field)[rows].to(device) for field in ('tokens', 'mask', 'labels'))
            logits, _, details = model(ids, mask, details=True)
            if not bool(logits.isfinite().all()):
                raise FloatingPointError('Nonfinite internal audit logits')
            raw_src, _ = source.prefix_raw_events(ids, mask)
            if job.arm.startswith('F') and not torch.equal(raw_src, details['embed']['codes']):
                raise AssertionError('Frozen prefix produced different signed codes than its source')
            valid_correct += int((logits.argmax(-1) == labels).sum())
            counts.add(details, mask, raw_src)
        if valid_correct != expected['correct']:
            raise AssertionError(f'{label} does not reproduce its internal validation correct count')
        states[label] = dict(epoch=epoch, correct=valid_correct, n=n_valid, model_sha256=_tensor_digest(weights),
                             counts=counts.report(model), changed_prefix=changes, windows_unchanged=True, pad_zero=True)
    return dict(steps=record['completed_steps'], params=record['params'], **states)


def _paired_rates(counts):
    rows, issues = {}, []
    for site in ('embed', 'deep'):
        arms = {a: results['sites'][site] for a, results in counts.items()}
        rows[site] = {}
        for a, b in PAIRS:
            pa, pb = arms[a]['rates'], arms[b]['rates']
            rows[site][f'{a}/{b}'] = dict(rate_ratio=[x / y if y else None for x, y in zip(pa, pb, strict=True)],
                                         rate_delta=[x - y for x, y in zip(pa, pb, strict=True)])
        for slot, rates in enumerate(zip(*(v['rates'] for v in arms.values()), strict=True)):
            if any(not .17 <= r <= .23 for r in rates) or max(rates) - min(rates) > .03 + 1e-12:
                issues.append(f'{site}:slot-{slot}:activity')
        if site == 'embed':
            for a, s in arms.items():
                d = counts[a]['denominator_per_slot']
                for slot, (p, n) in enumerate(zip(s['pos'], s['neg'], strict=True)):
                    if min(p, n) / d < .005 or not .10 <= n / (p + n) <= .90:
                        issues.append(f'{a}:slot-{slot}:tails')
    return dict(pairs=rows, passes=not issues, issues=issues)


def _stored(path, identity, **anchors):
    if not path.exists():
        return None
    saved = read_json(_ordinary(path))
    if (saved['identity'] != identity or any(saved.get(k) != v for k, v in anchors.items())
            or saved['audit_digest'] != digest_object(saved['audit'])):
        raise ValueError(f'Frozen audit or checkpoint has changed: {path}')
    return saved


def _save_audit(path, identity, audit, **anchors):
    out = dict(identity=identity, audit_digest=digest_object(audit), audit=audit, **anchors)
    freeze(_ordinary(path), out)
    return out


def _cursor(record):
    epoch, next_batch, steps = (record[k] for k in ('epoch', 'next_batch', 'completed_steps'))
    if (type(epoch) is not int or type(next_batch) is not int or type(steps) is not int
            or record['complete'] is not False or not 0 <= epoch < EPOCHS or not 0 <= next_batch <= BATCHES
            or steps != epoch * BATCHES + next_batch or len(record['history']) != epoch
            or record['accumulator']['steps'] != next_batch
            or record['accumulator']['samples'] != min(next_batch * BATCH_SIZE, TRAIN_ROWS)):
        raise ValueError('Paused checkpoint does not point to the next uncommitted batch')


def _matrix(plan, digest, data, sources, device, directory, stop, deadline, clock, stopped, publish):
    complete, pairs = {}, {}
    seen_missing = False
    seen_unaudited = False
    for name in plan['order']:
        cell = directory / name
        ckpt, audit = (_ordinary(cell / f) for f in ('resume.pt', 'audit.json'))
        if (ckpt.exists() and (seen_missing or seen_unaudited)) or (audit.exists() and not ckpt.exists()):
            raise ValueError('Existing cell artifacts violate frozen FIFO order')
        seen_missing |= not ckpt.exists()
        seen_unaudited |= not audit.exists()
    for seed in SOURCE_SEEDS:
        if stopped():
            return publish(complete, pairs)
        rows = {plan['cells'][name]['arm']: name for name in plan['order'] if plan['cells'][name]['source_seed'] == seed}
        jobs = _pair_jobs(seed, sources[seed], data.vocab_size)
        pair_path = _ordinary(directory / f'seed-{seed:02d}' / 'preflight.json')
        pair_id = digest_object({'plan': digest, 'source_seed': seed})
        initial = _stored(pair_path, pair_id)
        if initial is None:
            if any((directory / name / 'resume.pt').exists() for name in rows.values()):
                raise ValueError('Checkpoint exists without its frozen paired initialization audit')
            initial_audit = _preflight(jobs, data, device, stopped)
            if initial_audit is None:
                return publish(complete, pairs)
            initial = _save_audit(pair_path, pair_id, initial_audit)
        matching = plan['matching'][str(seed)]
        if (matching['initial_suffix_sha256'] != _tensor_digest(jobs['FS'].suffix_state)
                or any(initial['audit'][k] != v for k, v in matching.items())):
            raise ValueError('Paired initialization or shared epoch permutations have changed')
        for arm, name in rows.items():
            if stopped():
                return publish(complete, pairs)
            cell = directory / name
            job = jobs[arm]
            identity = digest_object({'plan': digest, 'cell': plan['cells'][name]})
            checkpoint, audit_path = cell / 'resume.pt', cell / 'audit.json'
            if audit_path.exists():
                complete[name] = _stored(audit_path, identity, checkpoint_sha256=_sha_file(checkpoint),
                                         preflight_digest=initial['audit_digest'])
                continue
            if checkpoint.exists():
                state = read_checkpoint(cell, identity)
                if state['complete'] is not True:
                    _cursor(state)
                del state
            _ordinary(cell / '.writer.lock')
            outcome = train(job, data, cell, identity, device, stop=stop, deadline=deadline,
                            checkpoint_every=128, on_checkpoint=clock.flush)
            if outcome != 'complete' or stopped():
                return publish(complete, pairs)
            state = read_checkpoint(cell, identity, complete=True)
            audit = _audit_cell(state, job, data, device, stopped)
            del state
            if audit is None or stopped():
                return publish(complete, pairs)
            complete[name] = _save_audit(audit_path, identity, audit, checkpoint_sha256=_sha_file(checkpoint),
                                         preflight_digest=initial['audit_digest'])
            clock.flush()
        pairs[str(seed)] = dict(initial_digest=initial['audit_digest'], initial=_paired_rates(initial['audit']['counts']),
                                **{k: _paired_rates({a: complete[n]['audit'][k]['counts'] for a, n in rows.items()})
                                   for k in ('best', 'final')})
    return publish(complete, pairs, finished=True)


def train_matrix(args, stop, *, authorization):
    """Freeze/train the 40 internal-only PE9 cells, or return a resumable status.

    ``args`` is a namespace or dict with ``directory``, ``source``, ``smoke``,
    ``train`` (official train.tsv), ``device``, optional ``minutes`` and
    ``resume``. ``stop`` is a runner.Stop-like flag. The caller verifies the
    authorization and panel/protocol commitments before calling this function;
    only digest strings cross this boundary, never an external data path.
    ``resume`` clears only the runner's manual pause marker, never the budget.
    """
    authorization = _authorization(authorization)
    opts = _options(args)
    directory = opts['directory']
    budget = authorization['max_active_seconds']
    summary_path, plan_path, clock_path, auth_path, session_path = (_ordinary(directory / p) for p in
        ('summary.json', 'plan.json', 'clock.json', 'authorization.json', 'active-session.json'))
    _ordinary(directory / '.writer.lock')
    _ordinary(directory / 'pause.request')
    with single_writer(directory):
        if session_path.exists():
            raise ValueError('Unclean formal exit left active time unaccounted; independent review required')
        old_plan = read_json(plan_path) if plan_path.exists() else None
        if old_plan is not None and (old_plan.get('stage') != STAGE or old_plan.get('authorization') != authorization):
            raise ValueError('Formal run belongs to a different stage or frozen authorization')
        if auth_path.exists() and read_json(auth_path) != authorization:
            raise ValueError('Formal output is already bound to a different authorization')
        if old_plan is None and any(p.name not in {'.writer.lock', 'clock.json', 'summary.json', 'authorization.json'}
                                    for p in directory.iterdir()):
            raise ValueError('New PE9 experiment output must not contain existing run artifacts')
        previous = read_json(summary_path) if summary_path.exists() else {}
        digest = digest_object(old_plan) if old_plan is not None else None
        if previous.get('plan_digest') not in (None, digest):
            raise ValueError('Summary does not match the formal plan')
        if (old_plan is not None or previous) and not clock_path.is_file():
            raise ValueError('Missing active-time ledger for an existing PE9 run')
        if previous.get('status') == 'blocked_audit_or_training_error':
            raise ValueError('Previous formal integrity/training error requires independent review')
        clock = StageClock(directory)
        if type(clock.base) not in (float, int) or not math.isfinite(clock.base) or clock.base < 0:
            raise ValueError('Invalid formal active-time ledger')
        if previous and previous.get('active_seconds', 0) > clock.base:
            raise ValueError('Active-time ledger was rolled back behind the published summary')
        if previous.get('status') == 'internal_training_complete':
            # Idempotent status, not an evaluation gate. Evaluation must independently validate all artifacts.
            if digest is None or previous.get('complete_cells') != len(SOURCE_SEEDS) * len(ADAPTIVE_ARMS):
                raise ValueError('Completed formal summary does not match the frozen matrix')
            return previous
        stop = DirectoryStop(stop, directory, resume=opts['resume'])
        deadline = clock.deadline(budget, opts['minutes'])
        freeze(auth_path, authorization)
        atomic_json(session_path, {'authorization_sha256': authorization['authorization_sha256'],
                                   'prior_active_seconds': clock.base})

        def stopped():
            return stop.requested or time.monotonic() >= deadline

        def publish(cells=None, pairs=None, *, finished=False, failed=False):
            active = clock.active
            if failed:
                status = 'blocked_audit_or_training_error'
            elif active >= budget:
                status = 'paused_budget_exhausted'
            elif finished:
                status = 'internal_training_complete'
            elif stop.requested:
                status = 'paused_user_requested'
            else:
                status = 'paused_time_slice'
            if cells is None or (not finished and len(cells) < previous.get('complete_cells', 0)):
                checksums = previous.get('checkpoint_sha256', {})
                audits = previous.get('audit_digest', {})
                pair_audits = previous.get('pair_audits', {})
            else:
                checksums = {n: v['checkpoint_sha256'] for n, v in cells.items()}
                audits = {n: v['audit_digest'] for n, v in cells.items()}
                pair_audits = pairs
            out = dict(status=status, plan_digest=digest, active_seconds=active, max_active_seconds=budget,
                       total_cells=len(SOURCE_SEEDS) * len(ADAPTIVE_ARMS), complete_cells=len(checksums),
                       checkpoint_sha256=checksums, audit_digest=audits, pair_audits=pair_audits,
                       external_evaluation_performed=False)
            if finished:
                expected = set(plan['cells'])
                if set(checksums) != expected or set(pairs) != {str(s) for s in SOURCE_SEEDS}:
                    raise AssertionError('Internal completion requires all 40 cell and both checkpoint audits')
                diff = [(cells[_name(s, 'FS')]['audit']['best']['correct'] - plan['source']['cells'][str(s)]['best_correct'])
                        * 100 / len(data.valid.labels) for s in SOURCE_SEEDS]
                mean = sum(diff) / len(diff)
                out['internal'] = dict(fs_minus_source_pp=diff, mean_pp=mean, fs_readable=mean >= -2.,
                                       selected_rate_exposure_passes=all(pair['best']['passes'] for pair in pairs.values()))
            clock.flush()  # Persist at least the published active time before writing the summary.
            atomic_json(summary_path, out)
            return out

        try:
            if stopped() or previous.get('status') == 'paused_budget_exhausted':
                return publish()
            inputs = _prepare_plan(opts, authorization, stopped)
            if inputs is None or stopped():
                return publish()
            plan, data, sources, device = inputs
            clock.flush()
            digest = freeze(plan_path, plan)
            return _matrix(plan, digest, data, sources, device, directory, stop, deadline, clock, stopped, publish)
        except (AssertionError, FloatingPointError, KeyError, OSError, RuntimeError, ValueError):
            publish(failed=True)
            raise
        finally:
            clock.flush()
            session_path.unlink()
