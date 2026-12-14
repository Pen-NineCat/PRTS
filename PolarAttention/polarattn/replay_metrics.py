"""D1 paired frozen-replay measurements; no model, checkpoint or dataset I/O.

One accumulator covers one source seed, base mapping and intervention. Only
compact reductions and the two binary64 margins plus label per example survive
an update. Buckets are weighted by legal query rows (slots and heads), not by
samples; projected and residual vectors instead have one row per slot/token.
"""

from __future__ import annotations

from itertools import groupby
import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .replay_kernel import ReplayVariant

BUCKETS = ('1', '2-7', '8-31', '32+')
_BOUNDS = ((1, 1), (2, 7), (8, 31), (32, None))
_SCORE_COUNTS = ('score_positive', 'score_negative', 'score_zero', 'zero_score_rows')
_SCORE_MEANS = ('mean_score', 'mean_abs_score', 'mean_abs_row_mass', 'mean_cancellation', 'mean_context_rms')
_VECTOR_RMS = ('projected_rms', 'residual_input_rms', 'residual_rms')
_DEEP_COUNTS = ('elements', 'native_events', 'branch_events', 'crossing_up', 'crossing_down',
                'hard_flip_up', 'hard_flip_down')
_PRED_COUNTS = ('correct_both', 'error_both', 'correct_to_error', 'error_to_correct',
                'prediction_flip_to_positive', 'prediction_flip_to_negative')
_SHIFT_MEANS = ('mean_pooled_shift_rms', 'mean_abs_margin_shift', 'mean_signed_margin_shift',
                'mean_abs_margin_change')


def _divide(total: int | float | None, n: int | float | None) -> float | None:
    return total / n if total is not None and n else None


def _direction_and_rms(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    # Scale before squaring, including subnormal/very small contexts. Bulk
    # feature arithmetic remains in its input dtype; only row moments are FP64.
    scale = x.abs().amax(dim=-1, keepdim=True)
    unit_scale = x / torch.where(scale == 0, 1, scale)
    norm = torch.linalg.vector_norm(unit_scale, dim=-1, keepdim=True)
    rms = (norm.squeeze(-1).double() * scale.squeeze(-1).double()) / math.sqrt(x.shape[-1])
    return unit_scale / torch.where(norm == 0, 1, norm), rms, scale.squeeze(-1) != 0


def _rms(x: Tensor) -> Tensor:
    scale = x.abs().amax(dim=-1, keepdim=True)
    norm = torch.linalg.vector_norm(x / torch.where(scale == 0, 1, scale), dim=-1)
    return (norm.double() * scale.squeeze(-1).double()) / math.sqrt(x.shape[-1])


def _bucket_sum(selected: Tensor, fields: dict[str, Tensor], dtype: torch.dtype) -> dict[str, Tensor]:
    # Reduce slots/heads first, so only [4, metrics, B, L] is broadcast below.
    rows = torch.stack([x.sum(dim=(0, 2) if x.ndim == 4 else 0, dtype=dtype) for x in fields.values()])
    return dict(zip(fields, torch.where(selected[:, None], rows, 0).sum(dim=(-1, -2)).unbind(1), strict=True))


def _add(total: dict[str, Tensor], values: dict[str, Tensor]) -> None:
    if not total:
        total.update(values)
        return
    for name, value in values.items():
        total[name].add_(value)


def _host_totals(values: dict[str, Tensor]) -> dict:
    return dict(zip(values, torch.stack(tuple(values.values())).tolist(), strict=True))


def _shape(x: Tensor, shape: tuple, device: torch.device, *, dtype: torch.dtype | None = None) -> None:
    if (not isinstance(x, Tensor) or x.shape != shape or x.device != device
            or (x.dtype != dtype if dtype is not None else x.dtype not in (torch.float32, torch.float64))):
        raise ValueError(f'replay metric tensor must have shape {shape}, expected dtype and common device')


def _attention(native: ReplayVariant, branch: ReplayVariant, embed_codes: Tensor,
               selected: Tensor) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    row = native.rows.key_count
    token_rows = (row[0, :, 0, :] > 0).expand_as(row[:, :, 0, :])
    counts = {'rows': row > 0, 'legal_pairs': row, 'score_changed': branch.rows.score_changed,
              'score_sign_changed': branch.rows.score_sign_changed, 'output_rows': token_rows}
    moments = {}
    context_directions = []
    for prefix, variant in (('native', native), ('branch', branch)):
        trace = variant.rows
        direction, context_rms, nonzero_context = _direction_and_rms(variant.context)
        context_directions.append((direction, nonzero_context))
        counts.update({f'{prefix}.{name}': value for name, value in zip(
            _SCORE_COUNTS, (trace.score_pos, trace.score_neg, trace.score_zero, trace.zero_score), strict=True)})
        moments.update({f'{prefix}.{name}': value for name, value in zip(
            _SCORE_MEANS, (trace.score_sum, trace.score_abs_sum, trace.l1, trace.cancellation, context_rms), strict=True)})
        moments[f'{prefix}.projected_rms'] = _rms(variant.mixed).square()
        moments[f'{prefix}.residual_rms'] = _rms(variant.residual).square()
    (base_dir, base_nonzero), (branch_dir, branch_nonzero) = context_directions
    defined = base_nonzero & branch_nonzero
    counts['context_cosine_defined'] = defined
    moments['mean_context_cosine'] = torch.where(defined, (base_dir * branch_dir).sum(dim=-1).clamp(-1, 1), 0)
    moments['mean_context_shift_rms'] = _rms(branch.context - native.context)
    moments['mean_abs_row_mass_shift'] = (branch.rows.l1 - native.rows.l1).abs()
    moments['residual_input_rms'] = _rms(embed_codes).square()
    moments['projected_shift_rms'] = _rms(branch.mixed - native.mixed).square()
    moments['residual_shift_rms'] = _rms(branch.residual - native.residual).square()
    return _bucket_sum(selected, counts, torch.int64), _bucket_sum(selected, moments, torch.float64)


def _deep(native: ReplayVariant, branch: ReplayVariant, valid: Tensor, threshold: Tensor) -> dict[str, Tensor]:
    before, after = native.deep_u > threshold, branch.deep_u > threshold
    base_code, branch_code = native.deep_codes == 1, branch.deep_codes == 1
    return {name: (value & valid).sum(dtype=torch.int64) for name, value in zip(
        _DEEP_COUNTS,
        (torch.ones_like(before), base_code, branch_code, ~before & after, before & ~after,
         ~base_code & branch_code, base_code & ~branch_code), strict=True)} | {
        'invalid_deep': ((~torch.isfinite(native.deep_u) | ~torch.isfinite(branch.deep_u)
                          | ((native.deep_codes != 0) & ~base_code) | ((branch.deep_codes != 0) & ~branch_code)
                          | (base_code != before) | (branch_code != after)) & valid).any().to(torch.int64),
    }


def _classification(native: ReplayVariant, branch: ReplayVariant, labels: Tensor) -> tuple[dict, dict, Tensor]:
    # Subtract the original FP32 logits *in binary64*, as in the frozen scoring
    # protocol. Hard ties choose class 0; no use of rounded probabilities.
    base_logits, branch_logits = native.logits.double(), branch.logits.double()
    before, after = base_logits[:, 1] - base_logits[:, 0], branch_logits[:, 1] - branch_logits[:, 0]
    base_pred, branch_pred, positive = before > 0, after > 0, labels == 1
    base_ok, branch_ok = base_pred == positive, branch_pred == positive
    counts = dict(zip(_PRED_COUNTS, (x.sum(dtype=torch.int64) for x in (
        base_ok & branch_ok, ~base_ok & ~branch_ok, base_ok & ~branch_ok, ~base_ok & branch_ok,
        ~base_pred & branch_pred, base_pred & ~branch_pred)), strict=True))
    counts['invalid_labels'] = ((labels != 0) & ~positive).any().to(torch.int64)
    shift = after - before
    moments = dict(zip(_SHIFT_MEANS, (x.sum(dtype=torch.float64) for x in (
        _rms(branch.pooled - native.pooled), shift.abs(), shift, after.abs() - before.abs())), strict=True))
    return counts, moments, torch.stack((before, after, labels.double()), dim=1)


class ReplayMetrics:
    """Accumulate metrics comparing a branch with native on identical rows.

    The caller owns panel identity and batch order. Mask, embedding codes and
    threshold are frozen shared inputs. ``update`` performs no CPU transfer or
    scalar tensor reads; malformed tensors with invalid values fail at finalize.
    The report is JSON-ready and ``None`` represents an undefined statistic.
    """

    def __init__(self, *, seed: int, base: str, branch: str):
        if type(seed) is not int or seed < 0 or not isinstance(base, str) or not base or not isinstance(branch, str) or not branch:
            raise ValueError('replay metrics require a nonnegative seed and nonempty base/branch names')
        self.seed, self.base, self.branch = seed, base, branch
        self._shape, self._device = None, None
        self._bucket_counts: dict[str, Tensor] = {}
        self._bucket_moments: dict[str, Tensor] = {}
        self._counts: dict[str, Tensor] = {}
        self._moments: dict[str, Tensor] = {}
        self._panel: list[Tensor] = []
        self._changed_k = self._active_k = 0

    @torch.no_grad()
    def update(self, native: ReplayVariant, branch: ReplayVariant, labels: Tensor, *,
               valid_mask: Tensor, deep_threshold: Tensor, embed_codes: Tensor) -> None:
        if valid_mask.ndim != 2 or min(valid_mask.shape) < 1 or native.context.ndim != 5 or embed_codes.ndim != 4:
            raise ValueError('invalid replay metric batch dimensions')
        b, length = valid_mask.shape
        t, _, h, _, d = native.context.shape
        width, device = embed_codes.shape[-1], valid_mask.device
        dims = (t, h, length, d, width)
        if min(dims) < 1 or d * h != width:
            raise ValueError('replay metric context and model widths must agree')
        if self._shape is not None and (self._shape != dims or self._device != device):
            raise ValueError('replay dimensions and device must remain fixed within a unit')
        _shape(valid_mask, (b, length), device, dtype=torch.bool)
        _shape(labels, (b,), device, dtype=torch.int64)
        _shape(deep_threshold, (t, 1, 1, 1), device)
        _shape(embed_codes, (t, b, length, width), device)
        row_shape = (t, b, h, length)
        for variant in (native, branch):
            _shape(variant.context, (*row_shape, d), device)
            for vector in (variant.mixed, variant.residual, variant.deep_u, variant.deep_codes):
                _shape(vector, (t, b, length, width), device)
            _shape(variant.pooled, (b, t * width), device)
            _shape(variant.logits, (b, 2), device)
            for name in ('key_count', 'score_pos', 'score_neg', 'score_zero', 'score_changed', 'score_sign_changed'):
                _shape(getattr(variant.rows, name), row_shape, device, dtype=torch.int64)
            _shape(variant.rows.zero_score, row_shape, device, dtype=torch.bool)
            for name in ('score_sum', 'score_abs_sum', 'l1', 'cancellation'):
                _shape(getattr(variant.rows, name), row_shape, device)
        changed, active = branch.changed_k, branch.active_k
        if type(changed) is not int or type(active) is not int or not 0 <= changed <= active:
            raise ValueError('invalid K-permutation change counts')

        key_count = native.rows.key_count[0, :, 0, :]
        selected = torch.stack([(key_count >= lo) & (key_count <= hi if hi is not None else True)
                                for lo, hi in _BOUNDS])
        bucket_counts, bucket_moments = _attention(native, branch, embed_codes, selected)
        deep_counts = _deep(native, branch, valid_mask[None, :, :, None], deep_threshold)
        pred_counts, pred_moments, panel = _classification(native, branch, labels)
        bad_structure = ((native.rows.key_count != key_count[None, :, None]).any()
                         | (branch.rows.key_count != native.rows.key_count).any()
                         | ((key_count < 0) | (key_count > length) | ((key_count != 0) & ~valid_mask)).any()
                         | ~valid_mask.any(dim=1).all() | ~(torch.isfinite(deep_threshold) & (deep_threshold > 0)).all()
                         | native.rows.score_changed.any() | native.rows.score_sign_changed.any())
        _add(self._bucket_counts, bucket_counts)
        _add(self._bucket_moments, bucket_moments)
        _add(self._counts, deep_counts | pred_counts | {
            'invalid_structure': bad_structure.to(torch.int64),
            'empty_query_rows': (key_count == 0).sum(dtype=torch.int64) * (t * h),
            'valid_tokens': valid_mask.sum(dtype=torch.int64),
        })
        _add(self._moments, pred_moments)
        self._panel.append(panel)
        self._changed_k += changed
        self._active_k += active
        self._shape, self._device = dims, device

    def finalize(self) -> dict:
        """Return a unit snapshot; no batch activities or example order persist."""
        if self._shape is None:
            raise ValueError('cannot finalize replay metrics without batches')
        t, h, length, d, width = self._shape
        counts, moments = _host_totals(self._counts), _host_totals(self._moments)
        if any(counts[key] for key in ('invalid_structure', 'invalid_deep', 'invalid_labels')):
            raise ValueError('invalid replay masks, thresholds, hard codes, preactivations or labels')
        bc, bm = _host_totals(self._bucket_counts), _host_totals(self._bucket_moments)
        panel = torch.cat(self._panel).tolist()
        if (not all(math.isfinite(v) for group in bm.values() for v in group)
                or not all(math.isfinite(v) for v in moments.values())
                or not all(math.isfinite(v) for row in panel for v in row[:2])):
            raise ValueError('nonfinite replay metric moments or confidence margins')
        buckets = {name: _bucket({k: v[i] for k, v in bc.items()}, {k: v[i] for k, v in bm.items()})
                   for i, name in enumerate(BUCKETS)}
        deep = {key: counts[key] for key in _DEEP_COUNTS}
        deep['threshold_crossings'] = deep['crossing_up'] + deep['crossing_down']
        deep['hard_flips'] = deep['hard_flip_up'] + deep['hard_flip_down']
        for arm in ('native', 'branch'):
            deep[f'{arm}_event_rate'] = deep[f'{arm}_events'] / deep['elements']
        n = len(panel)
        pos = sum(int(row[2]) for row in panel)
        endpoints = {}
        for index, arm in enumerate(('native', 'branch')):
            groups = _score_groups(panel, index)
            endpoints[arm] = _score_metrics(groups, pos, n - pos) | {'score_groups': groups}
        paired = {key: counts[key] for key in _PRED_COUNTS} | {key: moments[key] / n for key in _SHIFT_MEANS}
        paired['prediction_flips'] = paired['correct_to_error'] + paired['error_to_correct']
        for key in ('accuracy', 'nll', 'auroc'):
            base, branch = endpoints['native'][key], endpoints['branch'][key]
            paired[f'change_{key}'] = branch - base if base is not None and branch is not None else None
        result = {
            'seed': self.seed, 'base': self.base, 'branch': self.branch,
            'dimensions': {'slots': t, 'heads': h, 'length': length, 'head_width': d, 'width': width},
            'empty_query_rows': counts['empty_query_rows'], 'valid_tokens': counts['valid_tokens'],
            'length_buckets': buckets, 'deep': deep,
            'classification': {'n': n, 'positive': pos, 'negative': n - pos, **endpoints, 'paired': paired},
            'k_permutation': {'changed': self._changed_k, 'active': self._active_k,
                              'changed_fraction': _divide(self._changed_k, self._active_k)},
        }
        validate_metrics(result, n_rows=n)
        return result


def _bucket(c: dict, m: dict) -> dict:
    result = {key: c[key] for key in ('rows', 'legal_pairs', 'score_changed', 'score_sign_changed')}
    rows, pairs = c['rows'], c['legal_pairs']
    out_rows = c['output_rows']
    output = {'rows': out_rows}

    def rms(key: str) -> float | None:
        return math.sqrt(m[key] / out_rows) if out_rows else None

    for arm in ('native', 'branch'):
        result[arm] = {key: c[f'{arm}.{key}'] for key in _SCORE_COUNTS} | {
            key: _divide(m[f'{arm}.{key}'], pairs if key in _SCORE_MEANS[:2] else rows) for key in _SCORE_MEANS}
        proj, inp, res = rms(f'{arm}.projected_rms'), rms('residual_input_rms'), rms(f'{arm}.residual_rms')
        output[arm] = dict(zip(_VECTOR_RMS, (proj, inp, res), strict=True)) | {
            'projected_to_residual_input_rms': _divide(proj, inp),
            'projected_to_residual_rms': _divide(proj, res),
        }
    defined = c['context_cosine_defined']
    result['paired'] = {
        'context_cosine_defined': defined, 'context_cosine_undefined': rows - defined,
        'mean_context_cosine': _divide(m['mean_context_cosine'], defined),
        'mean_context_shift_rms': _divide(m['mean_context_shift_rms'], rows),
        'mean_abs_row_mass_shift': _divide(m['mean_abs_row_mass_shift'], rows),
    }
    output['paired'] = {key: rms(key) for key in ('projected_shift_rms', 'residual_shift_rms')}
    return result | {'output': output}


def _score_groups(panel: list[list[float]], index: int) -> list[list[float | int]]:
    result = []
    for margin, entries in groupby(sorted(panel, key=lambda row: row[index]), key=lambda row: row[index]):
        pos = neg = 0
        for _, _, label in entries:
            if label == 1:
                pos += 1
            else:
                neg += 1
        result.append([margin if margin != 0 else 0.0, pos, neg])
    return result


def _score_metrics(groups: list, pos: int, neg: int) -> dict:
    """Reconstruct exact tie-aware AUROC counts and stable NLL from a receipt."""
    seen_pos = seen_neg = twice_wins = correct = 0
    previous = -math.inf
    losses, wrong_losses = [], []
    if type(groups) is not list or not groups or pos + neg <= 0:
        raise ValueError('empty replay score receipts')
    for group in groups:
        if type(group) is not list or len(group) != 3:
            raise ValueError('invalid replay score group')
        margin, p, n = group
        if (type(margin) is not float or not math.isfinite(margin) or margin <= previous
                or type(p) is not int or type(n) is not int or min(p, n) < 0 or p + n == 0):
            raise ValueError('replay score groups must be strictly ordered and nonempty')
        previous = margin
        twice_wins += p * (2 * seen_neg + n)
        seen_pos += p
        seen_neg += n
        wrong = n if margin > 0 else p
        correct += p + n - wrong
        soft = math.log1p(math.exp(-abs(margin)))
        losses.append((p + n) / (pos + neg) * soft)
        if wrong:
            wrong_losses.append((abs(margin) + soft, wrong))
            losses.append(wrong / (pos + neg) * abs(margin))
    if (seen_pos, seen_neg) != (pos, neg):
        raise ValueError('score group labels do not match replay panel counts')
    errors = pos + neg - correct
    den = 2 * pos * neg
    return {
        'correct': correct, 'errors': errors, 'accuracy': correct / (pos + neg),
        'nll': math.fsum(losses), 'error_nll': math.fsum(loss * (count / errors) for loss, count in wrong_losses) if errors else None,
        'auroc': _divide(twice_wins, den), 'auroc_numerator': twice_wins, 'auroc_denominator': den,
    }


def _require(condition: bool, description: str) -> None:
    if not condition:
        raise ValueError(f'invalid replay metrics: {description}')


def _count(value: int, upper: int | None = None) -> int:
    _require(type(value) is int and 0 <= value and (upper is None or value <= upper), 'integer count out of range')
    return value


def _number(value: float | None, measured: bool, low: float = -math.inf, high: float = math.inf) -> None:
    if measured:
        _require(type(value) is float and math.isfinite(value) and low <= value <= high, 'moment out of range')
    else:
        _require(value is None, 'undefined denominator must have a null value')


def _same(value: float | int | None, expected: float | int | None, description: str) -> None:
    _require(type(value) is type(expected) and value == expected, description)


def _validate_bucket(bucket: dict, lo: int, hi: int, t: int, h: int) -> tuple[int, int]:
    rows = _count(bucket['rows'])
    pairs = _count(bucket['legal_pairs'])
    _require(rows % (t * h) == 0 and rows * lo <= pairs <= rows * hi, 'bucket query/key denominators')
    changed = _count(bucket['score_changed'], pairs)
    sign_changed = _count(bucket['score_sign_changed'], changed)
    for arm in ('native', 'branch'):
        endpoint = bucket[arm]
        _require(sum(_count(endpoint[k], pairs) for k in _SCORE_COUNTS[:3]) == pairs, 'score sign counts')
        zero_rows = _count(endpoint['zero_score_rows'], rows)
        _require(zero_rows * lo <= endpoint['score_zero'] <= zero_rows * hi + (rows - zero_rows) * (hi - 1),
                 'all-zero row reconciliation')
        for key in _SCORE_MEANS:
            _number(endpoint[key], bool(rows), -math.inf if key == 'mean_score' else 0.)
        if rows:
            _require(abs(endpoint['mean_score']) <= endpoint['mean_abs_score'] + 1e-12
                     and endpoint['mean_cancellation'] <= endpoint['mean_abs_row_mass'] + 1e-12,
                     'absolute score or cancellation inequality')
    _require(sum(abs(bucket['native'][k] - bucket['branch'][k]) for k in _SCORE_COUNTS[:3]) <= 2 * sign_changed,
             'changed score signs disagree with endpoint counts')
    paired = bucket['paired']
    defined = _count(paired['context_cosine_defined'], rows)
    _same(paired['context_cosine_undefined'], rows - defined, 'cosine denominator')
    _number(paired['mean_context_cosine'], bool(defined), -1., 1.)
    for k in ('mean_context_shift_rms', 'mean_abs_row_mass_shift'):
        _number(paired[k], bool(rows), 0.)
    output = bucket['output']
    _same(output['rows'], rows // h, 'projected output row count')
    for arm in ('native', 'branch'):
        endpoint = output[arm]
        for k in _VECTOR_RMS:
            _number(endpoint[k], bool(rows), 0.)
        for k in ('residual_input', 'residual'):
            _same(endpoint[f'projected_to_{k}_rms'], _divide(endpoint['projected_rms'], endpoint[f'{k}_rms']),
                  'projected/residual RMS ratio')
    _same(output['native']['residual_input_rms'], output['branch']['residual_input_rms'], 'frozen residual path')
    for k in ('projected_shift_rms', 'residual_shift_rms'):
        _number(output['paired'][k], bool(rows), 0.)
    return rows, rows // (t * h)


def _validate_classification(cls: dict, n: int) -> None:
    _same(cls['n'], n, 'classification row count')
    pos = _count(cls['positive'], n)
    _same(cls['negative'], n - pos, 'class totals')
    positive_predictions = {}
    for arm in ('native', 'branch'):
        endpoint = cls[arm]
        groups = endpoint['score_groups']
        expected = _score_metrics(groups, pos, n - pos)
        for key, value in expected.items():
            _same(endpoint[key], value, f'{arm} score receipt: {key}')
        positive_predictions[arm] = sum(p + q for margin, p, q in groups if margin > 0)
    paired = cls['paired']
    counts = {k: _count(paired[k], n) for k in _PRED_COUNTS}
    flips = counts['correct_to_error'] + counts['error_to_correct']
    _same(paired['prediction_flips'], flips, 'paired prediction flips')
    to_pos, to_neg = counts['prediction_flip_to_positive'], counts['prediction_flip_to_negative']
    native_pos, branch_pos = positive_predictions['native'], positive_predictions['branch']
    _require(counts['correct_both'] + counts['error_both'] + flips == n and to_pos + to_neg == flips
             and to_pos - to_neg == branch_pos - native_pos and to_neg <= native_pos and to_pos <= n - native_pos
             and counts['correct_both'] + counts['correct_to_error'] == cls['native']['correct']
             and counts['correct_both'] + counts['error_to_correct'] == cls['branch']['correct'],
             'paired correctness and prediction contingency totals')
    for k in _SHIFT_MEANS:
        _number(paired[k], True, 0. if k in _SHIFT_MEANS[:2] else -math.inf)
    shift = paired['mean_abs_margin_shift']
    _require(all(abs(paired[k]) <= shift + 1e-12 * max(1, shift) for k in _SHIFT_MEANS[2:]),
             'paired signed margin shifts exceed absolute shift')
    # Marginal groups cannot reconstruct pairings, but do imply both signed
    # mean changes; independently check them without replay or example IDs.
    absolute_means = {arm: math.fsum(abs(s) * ((p + q) / n) for s, p, q in cls[arm]['score_groups'])
                      for arm in ('native', 'branch')}
    signed_means = {arm: math.fsum(s * ((p + q) / n) for s, p, q in cls[arm]['score_groups'])
                    for arm in ('native', 'branch')}
    tolerance = 1e-12 * max(1., *absolute_means.values())
    for k, means in (('mean_signed_margin_shift', signed_means), ('mean_abs_margin_change', absolute_means)):
        want = means['branch'] - means['native']
        _require(abs(paired[k] - want) <= tolerance, 'paired signed margin shift disagrees with score receipts')
    for k in ('accuracy', 'nll', 'auroc'):
        before, after = cls['native'][k], cls['branch'][k]
        _same(paired[f'change_{k}'], after - before if before is not None and after is not None else None,
              f'paired change in {k}')


def validate_metrics(metrics: dict, *, n_rows: int) -> None:
    """Validate a stored unit against its audited panel size without tensor I/O.

    Reconciles count/denominator identities and recomputes metrics that rank
    receipts support exactly. Pair-specific distances cannot be reconstructed
    from marginal score histograms; their counts/ranges are checked instead.
    """
    try:
        _require(type(n_rows) is int and n_rows > 0, 'panel size')
        _count(metrics['seed'])
        _require(all(isinstance(metrics[k], str) and metrics[k] for k in ('base', 'branch')), 'unit identity')
        t, h, length, d, width = (_count(metrics['dimensions'][k])
                                  for k in ('slots', 'heads', 'length', 'head_width', 'width'))
        _require(min(t, h, length, d, width) > 0 and d * h == width, 'unit dimensions')
        tokens = _count(metrics['valid_tokens'], n_rows * length)
        _require(tokens >= n_rows, 'each example needs a valid token')
        buckets = metrics['length_buckets']
        _require(buckets.keys() == set(BUCKETS), 'length bucket names')
        legal_rows = legal_tokens = 0
        for name, (lo, hi) in zip(BUCKETS, _BOUNDS, strict=True):
            rows, bucket_tokens = _validate_bucket(buckets[name], lo, min(hi or length, length), t, h)
            legal_rows += rows
            legal_tokens += bucket_tokens
        _require(legal_tokens <= tokens, 'legal query rows must come from valid tokens')
        _same(metrics['empty_query_rows'], n_rows * length * t * h - legal_rows, 'empty query rows')
        deep = metrics['deep']
        elements = tokens * t * width
        _same(deep['elements'], elements, 'deep denominator')
        for key in _DEEP_COUNTS[1:]:
            _count(deep[key], elements)
        for arm in ('native', 'branch'):
            _same(deep[f'{arm}_event_rate'], deep[f'{arm}_events'] / elements, 'deep event rate')
        up, down = deep['hard_flip_up'], deep['hard_flip_down']
        _same(deep['crossing_up'], up, 'strict threshold crossing up')
        _same(deep['crossing_down'], down, 'strict threshold crossing down')
        _same(deep['threshold_crossings'], up + down, 'total threshold crossings')
        _same(deep['hard_flips'], up + down, 'total deep code flips')
        _require(down <= deep['native_events'] and up <= elements - deep['native_events']
                 and up - down == deep['branch_events'] - deep['native_events'], 'directional deep code flips')
        _validate_classification(metrics['classification'], n_rows)
        perm = metrics['k_permutation']
        active = _count(perm['active'], tokens * t * width)
        changed = _count(perm['changed'], active)
        _same(perm['changed_fraction'], _divide(changed, active), 'K-permutation changed fraction')
    except (AttributeError, KeyError, TypeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError('malformed replay metrics report') from exc


def contrast_values(metrics: dict, *, endpoint: str = 'branch') -> dict[str, float | None]:
    """Return pool-weighted endpoint levels and normalized paired diagnostics.

    Endpoint levels can be contrasted across interventions in the same seed/base
    (including the D1-A factorial). Paired distances refer to native, and are
    not distances between two non-native branches. Accuracy and rates are
    fractions, not percentages. No bucket or panel row is an independent seed.
    """
    if endpoint not in ('native', 'branch'):
        raise ValueError('expected native or branch replay endpoint')
    buckets, deep, cls = metrics['length_buckets'], metrics['deep'], metrics['classification']
    paired = cls['paired']
    occupied = [b for b in buckets.values() if b['rows']]
    rows = sum(b['rows'] for b in occupied)
    pairs = sum(b['legal_pairs'] for b in occupied)
    output_rows = sum(b['output']['rows'] for b in occupied)
    cosine_rows = sum(b['paired']['context_cosine_defined'] for b in occupied)
    result = {k: cls[endpoint][k] for k in ('accuracy', 'nll', 'auroc')}
    for k in _SCORE_MEANS:
        den = 'legal_pairs' if k in _SCORE_MEANS[:2] else 'rows'
        result[k] = _divide(math.fsum(b[den] * b[endpoint][k] for b in occupied), pairs if den == 'legal_pairs' else rows)
    for k in _VECTOR_RMS:
        ms = _divide(math.fsum(b['output']['rows'] * b['output'][endpoint][k]**2 for b in occupied), output_rows)
        result[k] = math.sqrt(ms) if ms is not None else None
    for k in ('residual_input', 'residual'):
        result[f'projected_to_{k}_rms'] = _divide(result['projected_rms'], result[f'{k}_rms'])
    result.update({
        'score_changed_rate': _divide(sum(b['score_changed'] for b in occupied), pairs),
        'score_sign_changed_rate': _divide(sum(b['score_sign_changed'] for b in occupied), pairs),
        'mean_context_cosine': _divide(math.fsum(b['paired']['context_cosine_defined'] * b['paired']['mean_context_cosine']
                                                for b in occupied if b['paired']['context_cosine_defined']), cosine_rows),
        'context_cosine_undefined_rate': _divide(rows - cosine_rows, rows),
        'deep_event_rate': deep[f'{endpoint}_event_rate'],
        'deep_threshold_crossing_rate': deep['threshold_crossings'] / deep['elements'],
        'deep_hard_flip_rate': deep['hard_flips'] / deep['elements'],
        **{k: paired[k] for k in _SHIFT_MEANS},
        **{f'{k}_rate': paired[k] / cls['n'] for k in ('correct_to_error', 'error_to_correct', 'prediction_flips')},
    })
    for k in ('mean_context_shift_rms', 'mean_abs_row_mass_shift'):
        result[k] = _divide(math.fsum(b['rows'] * b['paired'][k] for b in occupied), rows)
    for k in ('projected_shift_rms', 'residual_shift_rms'):
        ms = _divide(math.fsum(b['output']['rows'] * b['output']['paired'][k]**2 for b in occupied), output_rows)
        result[k] = math.sqrt(ms) if ms is not None else None
    return result
