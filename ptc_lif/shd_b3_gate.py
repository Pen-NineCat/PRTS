"""B3-M: unlabeled B1 calibration and validation-only gate exposure audit."""

import hashlib
import io
import math
from pathlib import Path

import numpy as np
import torch

from .shd import _PILOT_SEEDS, _run_dir
from .shd_train import CALIBRATED_VARIANT, RunConfig, _Classifier, _batch, _device, _load, _validate_cache


_CAL_PREFIX = 'B3-cal-v1:'
_CAL_SAMPLES = 1024
_CAL_MIN_EVENTS = 1024
_MIN_H = 0.25
_TARGET_G = 0.8
_AUDIT_MIN_EVENTS = 128
_AUDIT_MIN_SPREAD = 0.5
_SATURATED_G = 0.95
_SIGNS = (('positive', 1), ('negative', -1))


def _source_config(seed):
    return RunConfig('event', seed, 4)


def _calibration_ids(train_ids):
    ids = [int(sample_id) for sample_id in train_ids]
    if len(ids) < _CAL_SAMPLES:
        raise ValueError(f'B3-M calibration requires {_CAL_SAMPLES} training IDs')
    return sorted(ids, key=lambda i: (hashlib.sha256(f'{_CAL_PREFIX}{i}'.encode('ascii')).digest(), i))[:_CAL_SAMPLES]


def _input_only(cache, ids, device):
    # Match SHDCache.batch's unpacking and layout, without reading labels even
    # to bound the IDs (membership/range was checked at cache verification).
    bits = np.unpackbits(cache._packed[ids], axis=1, count=cache.steps * cache.channels,
                         bitorder='little')
    return (torch.from_numpy(bits.reshape(len(ids), cache.steps, cache.channels))
            .to(device=device, dtype=torch.float32).transpose(0, 1))


def _source_model(b1, config, cache, device):
    path = _run_dir(b1, 'pilot', config) / 'latest.pt'
    raw = path.read_bytes()
    # Hash the exact snapshot that supplies the weights, not a separate read.
    digest = hashlib.sha256(raw).hexdigest()
    try:
        state = _load(io.BytesIO(raw), config)
    except ValueError as exc:
        raise ValueError(f'invalid B1 event calibration checkpoint: {path}') from exc
    if (state['status'] != 'complete' or state['epoch'] != config.epochs or state['next_batch'] != 0
            or state['dataset_fingerprint'] != cache.fingerprint or state['device'] != str(device)):
        raise ValueError(f'incomplete or incompatible B1 event calibration checkpoint: {path}')
    weights = state['model']  # Last epoch, deliberately not state['best_model'].
    if any(w.dtype != torch.float32 or not torch.isfinite(w).all().item() for w in weights.values()):
        raise ValueError(f'non-finite or non-FP32 B1 event weights: {path}')
    model = _Classifier(config)
    model.load_state_dict(weights)
    return model.to(device).eval(), {'seed': config.seed, 'path': path.relative_to(b1).as_posix(),
                                    'sha256': digest, 'epoch': state['epoch']}


def _channel_rows(tensor, hidden):
    # Each row is the observations for one channel across time and examples.
    if tensor.dtype != torch.float32:
        raise ValueError('B3-M requires an FP32 inference trajectory')
    return np.ascontiguousarray(tensor.cpu().numpy().reshape(-1, hidden).T)


def _require_finite(*arrays):
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError('non-finite value in B3-M inference or gate statistics')


def _quantiles(values, probabilities):
    # Exact order statistics with linear interpolation at (n - 1) * p;
    # no per-batch averaging, histogram approximation, or FP32 interpolation.
    return np.quantile(np.asarray(values, dtype=np.float64), probabilities, method='linear').tolist()


def _calibration_summary(channels):
    counts = [int(values.size) for values in channels]
    if sum(counts) < _CAL_MIN_EVENTS:
        raise ValueError(f'B3-M calibration requires at least {_CAL_MIN_EVENTS} pooled firing events')
    _require_finite(*channels)
    pooled_q10, pooled_q90 = _quantiles(np.concatenate(channels), (0.1, 0.9))
    fallback = [i for i, count in enumerate(counts) if count < _CAL_MIN_EVENTS]
    quantiles = [_quantiles(v, (0.1, 0.9)) if v.size >= _CAL_MIN_EVENTS else [pooled_q10, pooled_q90]
                 for v in channels]
    q10, q90 = np.asarray(quantiles, dtype=np.float64).T
    h = (q90 - q10) / (2 * math.atanh(_TARGET_G))
    m32 = ((q10 + q90) / 2).astype(np.float32)
    h32 = np.maximum(h, _MIN_H).astype(np.float32)
    _require_finite(m32, h32)
    return {'m': m32.tolist(), 'h': h32.tolist(), 'events_by_channel': counts,
            'pooled_events': sum(counts), 'pooled_q10': pooled_q10, 'pooled_q90': pooled_q90,
            'q10': q10.tolist(), 'q90': q90.tolist(), 'fallback_channels': fallback,
            'scale_floor_channels': np.flatnonzero(h < _MIN_H).tolist()}


@torch.no_grad()
def calibrate(b1, cache, device, stop) -> dict | None:
    """Return immutable-buffer values and provenance; discard partial runs on stop."""
    if cache.kind != 'train' or cache.steps < 2:
        raise ValueError('B3-M calibration requires the verified B1 training cache')
    if stop():
        return None
    b1, device = Path(b1), _device(device)
    ids = _calibration_ids(cache.train_ids)
    channels = None
    sources = []
    with torch.autocast(device_type=device.type, enabled=False):
        for seed in _PILOT_SEEDS:
            if stop():
                return None
            config = _source_config(seed)
            _validate_cache(cache, 'train', config)
            model, source = _source_model(b1, config, cache, device)
            if channels is None:
                channels = [[] for _ in range(config.hidden)]
            source_counts = [0] * config.hidden
            for offset in range(0, len(ids), config.batch_size):
                if stop():
                    return None
                x = _input_only(cache, ids[offset:offset + config.batch_size], device)
                trace = model.neuron(model.input(x))
                spikes = _channel_rows(trace.spikes, config.hidden)
                residuals = _channel_rows(trace.post_reset, config.hidden)
                _require_finite(spikes, residuals)
                # Each row is time-major: the last B positions are not reused.
                exposed = slice(None, -x.shape[1])
                for channel, (spike, residual) in enumerate(zip(spikes[:, exposed], residuals[:, exposed])):
                    # Convert the real FP32 residual before computing z in FP64.
                    selected = residual[spike != 0].astype(np.float64)
                    z = np.log1p(np.abs(selected))
                    channels[channel].append(z)
                    source_counts[channel] += int(z.size)
                del x, trace
            source['events_by_channel'] = source_counts
            sources.append(source)
    if stop():
        return None
    merged = [np.concatenate(chunks) for chunks in channels]
    del channels
    stats = _calibration_summary(merged)
    return {'schema': 1, 'device': str(device), 'train_fingerprint': cache.fingerprint,
            'ids': ids, 'id_hash_prefix': _CAL_PREFIX, 'checkpoint_weight_key': 'model',
            'source_checkpoints': sources, **stats}


def _distribution(values):
    if not values.size:
        return {'q10': None, 'q50': None, 'q90': None, 'q90_minus_q10': None}
    q10, q50, q90 = _quantiles(values, (0.1, 0.5, 0.9))
    return {'q10': q10, 'q50': q50, 'q90': q90, 'q90_minus_q10': q90 - q10}


def _gate_and_beta(neuron, trace):
    gates, retentions = [], []
    for residual, previous in zip(trace.post_reset[:-1], trace.spikes[:-1]):
        # Match the recurrence's dtype, shape and operation order. In
        # particular, do not recalculate g or beta from FP64 residuals.
        g = neuron._calibrated_gate(residual)
        fired = previous.abs()
        beta = (neuron.a + neuron.f * fired + neuron.d * fired * g).sigmoid()
        gates.append(g)
        retentions.append(beta)
    return torch.stack(gates), torch.stack(retentions)


def _audit_metrics(observations, positions):
    g, beta, abs_residual = observations.T
    events = int(g.size)
    # Compare the measured FP32 values to the frozen mathematical threshold
    # without first rounding the threshold down to the nearest FP32 value.
    saturated = int(np.count_nonzero(np.abs(g.astype(np.float64)) >= _SATURATED_G))
    gate = _distribution(g)
    qualifies = (events >= _AUDIT_MIN_EVENTS and gate['q90_minus_q10'] >= _AUDIT_MIN_SPREAD
                 and 5 * saturated <= events)
    return {'events': events, 'positions': positions, 'firing_rate': events / positions,
            'saturated': saturated, 'fraction_saturated': saturated / events if events else None,
            'meets_channel_criteria': bool(qualifies), 'g': gate, 'beta': _distribution(beta),
            'abs_residual': _distribution(abs_residual)}


@torch.no_grad()
def audit(model, config, cache, device, stop) -> dict | None:
    """Audit a caller-loaded earliest-best model on the original validation IDs."""
    _validate_cache(cache, 'train', config)
    if cache.steps < 2 or not len(cache.val_ids):
        raise ValueError('B3-M audit requires nonempty validation data and at least two steps')
    if stop():
        return None
    if (config.variant != CALIBRATED_VARIANT or model.neuron.variant != config.variant
            or model.neuron.channels != config.hidden):
        raise ValueError('B3-M audit requires a calibrated magnitude model matching its config')
    device = _device(device)
    model.eval()
    neuron = model.neuron
    parameters = (neuron.a, neuron.f, neuron.d, neuron.gate_m, neuron.gate_h)
    if any(t.dtype != torch.float32 or t.device != device or not torch.isfinite(t).all().item()
           for t in parameters) or not (neuron.gate_h > 0).all().item():
        raise ValueError('B3-M audit requires finite FP32 model logits and calibration buffers')
    ids = cache.val_ids
    correct = 0
    all_spikes = {name: 0 for name, _ in _SIGNS}
    events = {name: [[] for _ in range(config.hidden)] for name, _ in _SIGNS}
    with torch.autocast(device_type=device.type, enabled=False):
        for offset in range(0, len(ids), config.batch_size):
            if stop():
                return None
            x, labels = _batch(cache, ids[offset:offset + config.batch_size], device)
            trace = neuron(model.input(x))
            logits = model.head(trace.spikes.mean(dim=0))
            correct += int((logits.argmax(dim=1) == labels).sum().item())

            g, beta = _gate_and_beta(neuron, trace)
            spikes = _channel_rows(trace.spikes, config.hidden)
            residuals = _channel_rows(trace.post_reset, config.hidden)
            abs_residual = np.abs(residuals[:, :-x.shape[1]])
            gate, retention = (_channel_rows(t, config.hidden) for t in (g, beta))
            _require_finite(spikes, residuals, gate, retention, logits.cpu().numpy())
            for name, sign in _SIGNS:
                all_spikes[name] += int(np.count_nonzero(spikes == sign))
                exposed = spikes[:, :-x.shape[1]] == sign  # Drop the final time step.
                for channel, mask in enumerate(exposed):
                    observations = np.column_stack((gate[channel, mask], retention[channel, mask],
                                                    abs_residual[channel, mask]))
                    events[name][channel].append(observations)
            del x, labels, trace, logits, g, beta
    if stop():
        return None

    per_channel_positions = len(ids) * (cache.steps - 1)
    positions = per_channel_positions * config.hidden
    full_positions = len(ids) * cache.steps * config.hidden
    abs_d = neuron.d.abs().cpu().numpy()
    signs = {}
    for name, sign in _SIGNS:
        observed = [np.concatenate(chunks, axis=0) for chunks in events.pop(name)]
        pooled = _audit_metrics(np.concatenate(observed, axis=0), positions)
        channels = [{'channel': channel, 'abs_d': float(abs_d[channel]),
                     **_audit_metrics(value, per_channel_positions)}
                    for channel, value in enumerate(observed)]
        pooled['abs_d_event_weighted'] = _distribution(np.repeat(abs_d, [row['events'] for row in channels]))
        qualifying = [row for row in channels if row['meets_channel_criteria']]
        covered = sum(row['events'] for row in qualifying)
        count = pooled['events']
        signs[name] = {'sign': sign, 'passed': count > 0 and 5 * covered >= 4 * count,
                       'passing_channels': len(qualifying), 'covered_events': covered,
                       'coverage': covered / count if count else None,
                       'pooled': pooled, 'channels': channels}
    firing_rates = {name: count / full_positions for name, count in all_spikes.items()}
    firing_rates['silent'] = (full_positions - sum(all_spikes.values())) / full_positions
    return {'schema': 1, 'seed': config.seed, 'device': str(device),
            'train_fingerprint': cache.fingerprint, 'passed': all(row['passed'] for row in signs.values()),
            'correct': correct, 'count': len(ids), 'signs': signs,
            'spike_counts': {**all_spikes, 'positions': full_positions}, 'spike_rates': firing_rates,
            'abs_d': {'channels': abs_d.tolist(), **_distribution(abs_d)},
            'thresholds': {'min_events': _AUDIT_MIN_EVENTS, 'min_g_spread': _AUDIT_MIN_SPREAD,
                           'saturated_abs_g': _SATURATED_G, 'max_saturation_fraction': 0.2,
                           'min_sign_coverage': 0.8}}
