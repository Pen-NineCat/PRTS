"""PA1 CUDA timing probe and deterministic budget arithmetic (no corpus I/O)."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import time

import torch
from torch.nn import functional as F

from polarenc import runner
from polarenc.data import MAX_VOCAB_SIZE

from . import auditing
from .fixtures import ARMS, arm_id
from .pilot_protocol import (
    CHECKPOINT_EVERY, DOSES, FORMAL_SECONDS as FORMAL_CAP_SECONDS, PILOT_SECONDS as PILOT_CAP_SECONDS,
    SEEDS, TIMING_SECONDS as TIMING_CAP_SECONDS, PilotJob, file_sha256,
)

HEADROOM = 1.25
BATCH_SIZE = 64
WARMUP_BATCHES = 2
MEASURED_BATCHES = 6
CHECKPOINT_SAMPLES = 2
SEED = SEEDS[0]
REGULARIZER = DOSES[0]
PILOT_EPOCHS, FORMAL_EPOCHS = 4, 6
PILOT_REPEATS, FORMAL_REPEATS = len(SEEDS) * len(DOSES), 10  # seeds × lambda levels per arm


def _seconds(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError('Expected finite nonnegative seconds')
    return float(value)


def _samples(record, key):
    values = record[key]
    if len(values) != MEASURED_BATCHES:
        raise ValueError(f'Expected {MEASURED_BATCHES} measured samples for {key}')
    return max(map(_seconds, values))


def _warmup_extra(record, key, rate):
    values = record[key]
    if len(values) != WARMUP_BATCHES:
        raise ValueError(f'Expected {WARMUP_BATCHES} warm-up samples for {key}')
    return math.fsum(max(0., _seconds(value) - rate) for value in values)


def estimate_budget(records, *, pilot_rows, valid_rows, formal_rows, preparation_seconds=0.,
                    formal_vocab_scale=1.) -> dict:
    """Project all 54 PA1 and 90 PA2 cells from the same nine complete timing records.

    Costs use the slowest measured full batch of each type within each arm;
    every epoch includes validation, and every cell includes one best audit.
    The per-cell and matrix ``*_seconds`` costs include 25% headroom unless
    explicitly labeled as measured rates. Formal is only an extrapolation.
    """
    counts = (pilot_rows, valid_rows, formal_rows)
    if any(type(v) is not int or v < 1 for v in counts) or formal_rows < pilot_rows:
        raise ValueError('Invalid projection row counts')
    preparation = _seconds(preparation_seconds)
    scale = _seconds(formal_vocab_scale)
    if scale < 1.:
        raise ValueError('Formal vocabulary scaling must be at least one')
    expected = [arm_id(*arm) for arm in ARMS]
    by_arm = {}
    for record in records:
        name = record['arm']
        if name not in expected or name in by_arm:
            raise ValueError('Duplicate or unexpected timing arm')
        by_arm[name] = record
    if set(by_arm) != set(expected):
        raise ValueError('Budget requires all nine timing arms')

    pilot_batches, val_batches, formal_batches = [(n + BATCH_SIZE - 1) // BATCH_SIZE for n in counts]
    arm_seconds = {}
    for name in expected:
        record = by_arm[name]
        train = _samples(record, 'train_step_seconds')
        val = _samples(record, 'validation_step_seconds')
        audit = _samples(record, 'audit_step_seconds')
        train_extra = _warmup_extra(record, 'train_warmup_seconds', train)
        val_extra = _warmup_extra(record, 'validation_warmup_seconds', val)
        audit_extra = _warmup_extra(record, 'audit_warmup_seconds', audit)
        setup = _seconds(record['setup_seconds'])
        calibration = _seconds(record['calibration_seconds'])
        snapshot = _seconds(record['snapshot_seconds'])
        audit_setup = _seconds(record['audit_setup_seconds'])
        audit_finish = _seconds(record['audit_finish_seconds'])
        if len(record['checkpoint_seconds']) != CHECKPOINT_SAMPLES:
            raise ValueError('Missing checkpoint timing samples')
        checkpoint = max(map(_seconds, record['checkpoint_seconds']))

        def cell(epochs, train_batches, vocab_scale):
            steps = epochs * train_batches
            # Initial commit, one per CHECKPOINT_EVERY steps globally, and one after each validation.
            # Peak save includes populated AdamW state and the best tensor snapshot.
            commits = 1 + steps // CHECKPOINT_EVERY + epochs
            train_cost = (train * steps + train_extra) * vocab_scale
            val_cost = val * val_batches * epochs + val_extra
            audit_cost = audit_setup * vocab_scale + audit * val_batches + audit_extra + audit_finish
            setup_cost = setup * vocab_scale + calibration
            checkpoint_cost = (checkpoint * commits + snapshot * epochs) * vocab_scale
            return {
                'train_steps': steps, 'validation_batches': epochs * val_batches,
                'audit_batches': val_batches, 'checkpoint_writes': commits,
                'train_seconds': HEADROOM * train_cost, 'validation_seconds': HEADROOM * val_cost,
                'audit_seconds': HEADROOM * audit_cost, 'setup_and_calibration_seconds': HEADROOM * setup_cost,
                'checkpoint_seconds': HEADROOM * checkpoint_cost,
                'total_seconds': HEADROOM * math.fsum((train_cost, val_cost, audit_cost, setup_cost, checkpoint_cost)),
            }

        pilot = cell(PILOT_EPOCHS, pilot_batches, 1.)
        formal = cell(FORMAL_EPOCHS, formal_batches, scale)
        # The top-level audit cost is the whole-validation PA1 audit reservation per cell.
        arm_seconds[name] = {'audit_seconds': pilot['audit_seconds'], 'pilot': pilot, 'formal': formal}

    pilot_estimate = math.fsum((preparation * HEADROOM,
                               PILOT_REPEATS * math.fsum(a['pilot']['total_seconds'] for a in arm_seconds.values())))
    formal_estimate = math.fsum((preparation * HEADROOM,
                                FORMAL_REPEATS * math.fsum(a['formal']['total_seconds'] for a in arm_seconds.values())))
    if not math.isfinite(pilot_estimate) or not math.isfinite(formal_estimate):
        raise ValueError('Projection must remain finite')
    return {
        'pilot_estimated_seconds': pilot_estimate, 'formal_estimated_seconds': formal_estimate,
        'pilot_within_budget': pilot_estimate <= PILOT_CAP_SECONDS,
        'formal_within_budget': formal_estimate <= FORMAL_CAP_SECONDS,
        'pilot_cap_seconds': PILOT_CAP_SECONDS, 'formal_cap_seconds': FORMAL_CAP_SECONDS,
        'headroom_multiplier': HEADROOM, 'formal_vocab_scale': scale,
        'arm_seconds': arm_seconds,
        'pilot_cells': len(ARMS) * PILOT_REPEATS, 'formal_cells': len(ARMS) * FORMAL_REPEATS,
        'pilot_rows': pilot_rows, 'valid_rows': valid_rows, 'formal_rows': formal_rows,
    }


class _Blocked(Exception):
    pass


class _Timer:
    def __init__(self, device, stop, deadline):
        self.device, self.stop, self.deadline = device, stop, deadline
        self.phase = 'start'
        self.observed = {}

    def check(self, phase, *, reserve=0.):
        self.phase = phase
        if self.stop is not None and self.stop.requested:
            raise _Blocked('stop_requested')
        if time.monotonic() + reserve >= self.deadline:
            raise _Blocked('timing_cap' if reserve == 0. else 'timing_reservation')

    def measure(self, phase, work):
        # Do not begin an expensive operation when even the observed sample would cross the deadline.
        self.check(phase, reserve=self.observed.get(phase, 0.))
        start = time.monotonic()
        value = work()
        torch.cuda.synchronize(self.device)
        duration = time.monotonic() - start
        self.check(phase)
        self.observed[phase] = max(duration, self.observed.get(phase, 0.))
        return duration, value


def _make_model(job, data, device):
    # The runner initializes on CPU then moves to the configured GPU.
    with torch.device('cpu'):
        model = job.model(data.vocab_size)
    return model.to(device=device, dtype=torch.float32)


def _step(job, model, optimizer, split, indexes, device, acc):
    """Mirror runner.train's full update, including copies and synchronous scalar metrics."""
    ids, mask, labels = runner._batch(split, indexes, device)
    optimizer.zero_grad(set_to_none=True)
    logits, rate = model(ids, mask)
    ce = F.cross_entropy(logits, labels)
    total = ce + job.regularizer * rate
    if not bool(torch.isfinite(total)):
        raise FloatingPointError('Nonfinite timing probe objective')
    total.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True, foreach=False)
    optimizer.step()
    loss_v, ce_v, rate_v, norm = [float(v) for v in (total.detach(), ce.detach(), rate.detach(), grad)]
    n = len(labels)
    acc['steps'] += 1
    acc['samples'] += n
    acc['total_loss'] += loss_v * n
    acc['ce_loss'] += ce_v * n
    acc['rate_loss'] += rate_v * n
    acc['grad_norm'] += norm
    acc['grad_max'] = max(acc['grad_max'], norm)
    acc['clipped'] += int(norm > 1.)


def _validation_batch(model, split, indexes, device, *, counters=None):
    """Match runner validation; in diagnostic mode also reconcile and aggregate actual counts."""
    ids, mask, labels = runner._batch(split, indexes, device)
    logits, _, *details = model(ids, mask, details=counters is not None)
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError('Nonfinite timing probe validation logits')
    correct = int((logits.argmax(-1) == labels).sum())
    nll = float(F.cross_entropy(logits, labels, reduction='sum'))
    if counters is not None:
        details = details[0]
        attention = details['attention']
        grouped = {
            'embed': (details['embed'], details['embed_codes'], (1, 2, 3)),
            'deep': (details['deep'], details['deep_codes'], (1, 2, 3)),
            'q': (attention['q_stats'], attention['q'], (1, 3, 4)),
            'k': (attention['k_stats'], attention['k'], (1, 3, 4)),
        }
        for name, (stats, codes, dims) in grouped.items():
            if stats is not None and (not torch.equal(stats['event'], (codes != 0).sum(dim=dims))
                                      or not (stats['denominator'] == mask.sum() * codes.shape[-1]).all().item()):
                raise ValueError(f'{name}: timing audit count or denominator mismatch')
            counters[name] = auditing._merge_quantizer(counters[name], stats)
        counts = {k: v for k, v in attention['mixing'].items() if k not in auditing._ROW_ARRAYS}
        counters['mixing'] = auditing._merge_counts(counters['mixing'], counts)
    return correct, nll


def _finish_audit(job, counters, off, diagnostic, n):
    # Apply the same count identities and reconcile the diagnostic and ordinary passes.
    if off[0] != diagnostic[0] or abs(off[1] - diagnostic[1]) / n > 1e-6:
        raise ValueError('Timing audit does not reproduce the ordinary validation sample')
    mixing = counters['mixing']
    if (not torch.equal(mixing['legal_pairs'], mixing['score_pos'] + mixing['score_neg'] + mixing['score_zero'])
            or not torch.equal(mixing['valid_rows'], auditing._sum_buckets(mixing['buckets'], 'rows'))
            or not torch.equal(mixing['zero_score_rows'], auditing._sum_buckets(mixing['buckets'], 'zero_score_rows'))):
        raise ValueError('Timing audit row or pair counts do not reconcile')
    if job.qk_mode == 'signed' and not torch.equal(mixing['coactive_products'],
                                                   mixing['same_products'] + mixing['opposite_products']):
        raise ValueError('Timing audit signed coactivity counts do not reconcile')
    return auditing._plain(counters)


def _arm_probe(job, data, device, path, timer, train_batches, validation_batches):
    record = {'arm': arm_id(job.qk_mode, job.mapping), 'qk_mode': job.qk_mode, 'mapping': job.mapping}

    def setup():
        torch.random.default_generator.manual_seed(job.seed)
        torch.cuda.manual_seed(job.seed)
        model = _make_model(job, data, device)
        optimizer = torch.optim.AdamW(model.optimizer_groups(), lr=3e-4, betas=(.9, .999), eps=1e-8,
                                      foreach=False, fused=False)
        return model, optimizer

    record['setup_seconds'], (model, optimizer) = timer.measure('model_setup', setup)
    record['calibration_seconds'], calibration = timer.measure(
        'cold_calibration', lambda: runner._plain(model.calibrate(data.calibration.tokens, data.calibration.mask,
                                                                  job.batch_size)))
    durations, acc = [], runner._epoch_accum()
    for indexes in train_batches:
        duration, _ = timer.measure('train_step', lambda: _step(job, model, optimizer, data.train, indexes, device, acc))
        durations.append(duration)
    record['train_warmup_seconds'] = durations[:WARMUP_BATCHES]
    record['train_step_seconds'] = durations[WARMUP_BATCHES:]

    model.eval()
    durations, off = [], [0, 0.]
    with torch.no_grad():
        for indexes in validation_batches:
            duration, (correct, nll) = timer.measure(
                'validation_batch', lambda: _validation_batch(model, data.valid, indexes, device))
            durations.append(duration)
            off[0] += correct
            off[1] += nll
    record['validation_warmup_seconds'] = durations[:WARMUP_BATCHES]
    record['validation_step_seconds'] = durations[WARMUP_BATCHES:]

    record['snapshot_seconds'], best = timer.measure('best_snapshot', lambda: runner._model_snapshot(model))
    record['params'] = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def checkpoint():
        # Populated optimizer moments and CPU best-state tensors are present in steady-state commits.
        # Match runner's serialization, fsync and atomic replace on the caller's filesystem.
        payload = {'format': runner.CHECKPOINT_FORMAT, 'identity': record['arm'], 'complete': True,
                   'model': model.state_dict(), 'best': {'model': best}, 'accumulator': acc,
                   'optimizer': optimizer.state_dict(), 'calibration': calibration, 'rng': runner._rng(device)}
        runner.atomic_file(path, lambda f: torch.save(payload, f))
        # PA1 also persists a small active-budget ledger after each runner commit.
        runner.atomic_json(path.with_name('budget.json'), {'plan_id': '0' * 64, 'sha256': '0' * 64,
                           'charged_seconds': 1., 'active_wall_anchor': 1., 'limit_seconds': PILOT_CAP_SECONDS})
        return path.stat().st_size

    record['checkpoint_seconds'] = []
    for _ in range(CHECKPOINT_SAMPLES):
        duration, record['checkpoint_bytes'] = timer.measure('checkpoint_write', checkpoint)
        record['checkpoint_seconds'].append(duration)

    del model, optimizer, best, checkpoint

    def audit_setup():
        completed = runner.read_checkpoint(path.parent, record['arm'], complete=True)
        digest = file_sha256(path)
        with torch.random.fork_rng(devices=[]):
            selected = _make_model(job, data, device).eval()
        selected.load_state_dict(completed['best']['model'])
        return selected, digest

    def audit_finish():
        n = len(validation_batches) * job.batch_size
        stats = _finish_audit(job, counters, off, diagnostic, n)
        runner.atomic_json(path.with_name('audit.json'), {'checkpoint_sha256': digest, 'audit': stats})

    counters = dict.fromkeys(('embed', 'q', 'k', 'deep', 'mixing'))
    durations, diagnostic = [], [0, 0.]
    with torch.inference_mode():
        record['audit_setup_seconds'], (selected, digest) = timer.measure('audit_setup', audit_setup)
        for indexes in validation_batches:
            duration, (correct, nll) = timer.measure(
                'audit_batch', lambda: _validation_batch(selected, data.valid, indexes, device, counters=counters))
            durations.append(duration)
            diagnostic[0] += correct
            diagnostic[1] += nll
        record['audit_finish_seconds'], _ = timer.measure('audit_finish', audit_finish)
    record['audit_warmup_seconds'] = durations[:WARMUP_BATCHES]
    record['audit_step_seconds'] = durations[WARMUP_BATCHES:]
    return record


def _require_cuda_fp32(device):
    if device.type != 'cuda' or device.index is None:
        raise ValueError('PA1 timing requires an explicit, caller-configured CUDA device')
    if (torch.get_default_dtype() != torch.float32 or torch.is_autocast_enabled('cuda')
            or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
            or not torch.are_deterministic_algorithms_enabled()):
        raise ValueError('PA1 timing requires caller-configured deterministic FP32 without AMP/TF32')


def profile(data, device, *, scratch: Path, stop=None, deadline=None, preparation_seconds=0.) -> dict:
    """Measure all nine physical arms on the fixed PA1 recipe. Never open a data path.

    ``data`` is the already-prepared pilot bundle. ``scratch`` should be in the
    run directory, for temporary checkpoint samples. ``deadline`` is an optional
    absolute ``time.monotonic()`` deadline, which can only shorten the 1800 s cap
    (including caller-reported preparation). Expensive work is cooperative: an
    in-flight CUDA/serialization operation cannot be preempted; crossing the
    deadline or lacking enough time for the next sample blocks admission.
    """
    start = time.monotonic()
    prep = _seconds(preparation_seconds)
    if deadline is not None and (type(deadline) not in (int, float) or not math.isfinite(deadline)):
        raise ValueError('Expected a finite absolute monotonic deadline')
    hard_end = start + (TIMING_CAP_SECONDS - prep)
    device = torch.device(device)
    timer = _Timer(device, stop, hard_end if deadline is None else min(hard_end, deadline))
    result = {
        'version': 1, 'status': 'blocked', 'blocked_reason': None, 'blocked_phase': None,
        'device': str(device), 'preparation_seconds': prep, 'timing_cap_seconds': TIMING_CAP_SECONDS,
        'seed': SEED, 'train_epoch_index': 0, 'regularizer': REGULARIZER, 'batch_size': BATCH_SIZE,
        'warmup_batches': WARMUP_BATCHES, 'measured_batches': MEASURED_BATCHES,
        'checkpoint_every': CHECKPOINT_EVERY, 'records': [], 'estimate': None,
    }
    try:
        timer.check('start')
        _require_cuda_fp32(device)
        take = WARMUP_BATCHES + MEASURED_BATCHES
        n_train, n_valid = len(data.train.labels), len(data.valid.labels)
        if min(n_train, n_valid) < take * BATCH_SIZE or len(data.calibration.tokens) == 0:
            raise _Blocked('insufficient_full_batches')
        formal_rows = data.metadata['internal_train']['rows']
        if type(formal_rows) is not int or formal_rows < n_train:
            raise ValueError('Pilot bundle lacks a valid formal internal-train row count')
        timer.check('prepare_probe')
        permutation = runner.order_for_epoch(n_train, SEED, 0)
        train_batches = [permutation[i * BATCH_SIZE:(i + 1) * BATCH_SIZE] for i in range(take)]
        validation_batches = [slice(i * BATCH_SIZE, (i + 1) * BATCH_SIZE) for i in range(take)]
        scratch = Path(scratch)
        scratch.mkdir(parents=True, exist_ok=True)
        timer.check('probe_setup')
        with tempfile.TemporaryDirectory(prefix='.timing-', dir=scratch) as temp, \
                torch.cuda.device(device), torch.random.fork_rng(devices=[device.index]):
            # Drain earlier work before the first sample; every sample ends with synchronization.
            timer.measure('cuda_synchronize', lambda: None)
            scales = []
            for mode, mapping in ARMS:
                timer.check('next_arm')
                job = PilotJob(SEED, mode, mapping, REGULARIZER, epochs=PILOT_EPOCHS)
                if (job.batch_size, job.max_len, job.width, job.heads, job.steps, job.ff_width) != (64, 64, 128, 4, 4, 256):
                    raise ValueError('PA1 timing recipe dimensions changed')
                record = _arm_probe(job, data, device, Path(temp) / 'resume.pt', timer,
                                    train_batches, validation_batches)
                result['records'].append(record)
                # PA2 may use a larger vocabulary. Use the largest parameter-count ratio
                # with the vocabulary cap as a conservative modeled factor for full train
                # and parameter-sensitive setup, snapshot and checkpoint (not a measurement).
                scales.append(1. + max(0, MAX_VOCAB_SIZE - data.vocab_size) * job.width / record['params'])
        timer.check('project')
        estimate = estimate_budget(result['records'], pilot_rows=n_train, valid_rows=n_valid,
                                   formal_rows=formal_rows, preparation_seconds=prep,
                                   formal_vocab_scale=max(scales))
        timer.check('finish')
        result.update(status='complete', estimate=estimate)
    except _Blocked as exc:
        result.update(blocked_reason=str(exc), blocked_phase=timer.phase)
    except torch.cuda.OutOfMemoryError:
        result.update(blocked_reason='cuda_out_of_memory', blocked_phase=timer.phase)
    elapsed = time.monotonic() - start
    total = prep + elapsed
    result.update(elapsed_seconds=elapsed, timing_total_seconds=total, timing_within_budget=total < TIMING_CAP_SECONDS)
    if result['status'] == 'complete' and (total >= TIMING_CAP_SECONDS or start + elapsed >= timer.deadline):
        result.update(status='blocked', estimate=None, blocked_reason='timing_cap', blocked_phase='finish')
    return result
