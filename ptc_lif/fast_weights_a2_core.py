"""A2 CPU FP64 write/read kernels, per-episode metrics, and step checks."""

import numpy as np
import torch

from .fast_weights import _encode_and_normalize
from .fast_weights_batch import append_readout

D_KEY, D_VALUE = 64, 16
TIE_ATOL = 1e-12
PROBE_ATOL = 1e-10
_ONE_HOT = np.eye(D_VALUE, dtype=np.float64)


def _episode_shape(batch, n_keys):
    if batch < 1 or n_keys < 2 or n_keys % 2:
        raise ValueError("expected a nonempty batch and an even number of logical keys")


def _indices(array, shape, upper, name):
    array = np.asarray(array)
    if array.shape != shape or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be an integer array of shape {shape}")
    if np.any((array < 0) | (array >= upper)):
        raise ValueError(f"{name} must be in [0, {upper})")
    return array.astype(np.int64, copy=False)


def _inputs(keys, write_ids, write_labels, targets, r1_start):
    raw = np.asarray(keys)
    if raw.ndim != 3 or raw.shape[-1] != D_KEY or raw.dtype.kind not in "iuf":
        raise ValueError(f"keys must be a real numeric array of shape [B, N, {D_KEY}]")
    if not np.isfinite(raw).all():
        raise ValueError("keys must be finite")
    batch, n_keys, _ = raw.shape
    _episode_shape(batch, n_keys)
    writes = (batch, n_keys * 3 // 2)
    ids = _indices(write_ids, writes, n_keys, "write_ids")
    labels = _indices(write_labels, writes, D_VALUE, "write_labels")
    goals = _indices(targets, (batch, n_keys), D_VALUE, "targets")
    if r1_start is not None:
        if (isinstance(r1_start, (bool, np.bool_))
                or not isinstance(r1_start, (int, np.integer))
                or not 0 <= r1_start < writes[1]):
            raise ValueError("r1_start must index a write event or be None for early order")
        if (ids[:, r1_start] < n_keys // 2).any():
            raise ValueError("the first R1 write must address a rewritten key")
    return raw, ids, labels, goals


def _step_size(rule, eta):
    if rule == "add":
        return 1.0
    if rule != "delta":
        raise ValueError(f"unknown write rule: {rule!r}")
    eta = float(eta)
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("delta eta must be finite and positive")
    return eta


def _tensor(array):
    # Torch cannot share negative strides, nonnative byte order, or read-only buffers.
    array = np.require(array, dtype=array.dtype.newbyteorder("="), requirements=["C", "W"])
    return torch.from_numpy(array)


def _encoded(raw, encoding):
    return _encode_and_normalize(_tensor(raw.astype(np.float64, copy=False)), encoding,
                                 torch.float64)


def _finite(scores, name):
    if not np.isfinite(scores).all():
        raise FloatingPointError(f"nonfinite {name}")
    return scores


def _read(weights, queries, empty):
    return torch.bmm(queries, weights.transpose(1, 2)).masked_fill_(empty, 0).numpy()


@torch.inference_mode()
def replay(keys, write_ids, write_labels, targets, r1_start, encoding, rule, eta):
    """Return (final, before, after) FP64 scores [B, N, 16] in logical-ID order.

    ``before``/``after`` capture the first actual R1 event, not an appended
    event. With early order (``r1_start=None``), neither snapshot is made.
    Add always uses unit steps, regardless of the requested delta step size.
    """
    raw, ids, labels, _ = _inputs(keys, write_ids, write_labels, targets, r1_start)
    alpha = _step_size(rule, eta)
    before = after = None
    with torch.autocast(device_type="cpu", enabled=False):
        queries = _encoded(raw, encoding)
        empty = ~queries.ne(0).any(dim=-1, keepdim=True)
        rows = torch.arange(len(raw), device="cpu")
        # Time-major gathering leaves each step contiguous across episodes.
        write_keys = queries[rows, _tensor(ids.T)]
        write_values = _tensor(_ONE_HOT[labels.T])
        weights = queries.new_zeros((len(raw), D_VALUE, D_KEY))
        for t, (key, value) in enumerate(zip(write_keys, write_values, strict=True)):
            if t == r1_start:
                before = _read(weights, queries, empty)
            if rule == "delta":
                value = (value - torch.bmm(weights, key.unsqueeze(-1)).squeeze(-1)) * alpha
            # With finite one-hot values a zero key makes this outer product zero.
            weights.add_(value.unsqueeze(-1) * key.unsqueeze(1))
            if t == r1_start:
                after = _read(weights, queries, empty)
        final = _read(weights, queries, empty)
    if before is not None:
        _finite(before, "pre-R1 scores")
        _finite(after, "first-step R1 scores")
    return _finite(final, "final scores"), before, after


def _scores(scores, shape, name):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return _finite(scores, name)


def _label_score(scores, labels):
    return np.take_along_axis(scores, labels[..., None], axis=-1)[..., 0]


def _margin(scores, labels):
    rivals = scores.copy()
    np.put_along_axis(rivals, labels[..., None], -np.inf, axis=-1)
    return _label_score(scores, labels) - rivals.max(axis=-1)


def _top1(scores):
    # argmax on the boolean eligibility mask selects the smallest eligible index.
    return (scores >= scores.max(axis=-1, keepdims=True) - TIE_ATOL).argmax(axis=-1)


def group_metrics(final, targets, initial, before=None) -> dict[str, np.ndarray]:
    """Compute episode-level metrics for O (first half) and R (second half).

    ``initial`` contains all original labels [B, N], including R's replaced
    labels. Late-only deltas compare final to pre-R1 O metrics (Top-1 as a
    rate, not a count). Late fields are omitted without ``before``.
    """
    final = np.asarray(final, dtype=np.float64)
    if final.ndim != 3 or final.shape[-1] != D_VALUE:
        raise ValueError(f"final must have shape [B, N, {D_VALUE}]")
    batch, n_keys, _ = final.shape
    _episode_shape(batch, n_keys)
    _finite(final, "final scores")
    targets = _indices(targets, (batch, n_keys), D_VALUE, "targets")
    initial = _indices(initial, (batch, n_keys), D_VALUE, "initial")
    m = n_keys // 2
    y_o, y_r = targets[:, :m], targets[:, m:]
    o, r = final[:, :m], final[:, m:]
    o_margin, r_margin = _margin(o, y_o), _margin(r, y_r)
    new_old = _label_score(r, y_r) - _label_score(r, initial[:, m:])
    metrics = {
        "o_top1_count": (_top1(o) == y_o).sum(axis=1, dtype=np.int64),
        "o_n": np.full(batch, m, dtype=np.int64),
        "o_margin_mean": o_margin.mean(axis=1),
        "o_margin_le_eps_count": (o_margin <= TIE_ATOL).sum(axis=1, dtype=np.int64),
        "o_margin_p10": np.quantile(o_margin, 0.1, axis=1, method="linear"),
        "r_success_count": (r_margin > TIE_ATOL).sum(axis=1, dtype=np.int64),
        "r_n": np.full(batch, m, dtype=np.int64),
        "r_top1_count": (_top1(r) == y_r).sum(axis=1, dtype=np.int64),
        "r_new_old_mean": new_old.mean(axis=1),
        "r_new_old_tie_count": (np.abs(new_old) <= TIE_ATOL).sum(axis=1, dtype=np.int64),
    }
    for group, scores, labels in (("o", o, y_o), ("r", r, y_r)):
        error = scores - _ONE_HOT[labels]
        avg = error.mean(axis=-1, keepdims=True)
        metrics[f"{group}_se"] = np.square(error).sum(axis=-1).mean(axis=1)
        metrics[f"{group}_bias"] = D_VALUE * np.square(avg[..., 0]).mean(axis=1)
        metrics[f"{group}_centered"] = np.square(error - avg).sum(axis=-1).mean(axis=1)
    if before is not None:
        pre = _scores(before, final.shape, "before")[:, :m]
        metrics["o_pre_top1_count"] = (_top1(pre) == y_o).sum(axis=1, dtype=np.int64)
        metrics["o_pre_margin_mean"] = _margin(pre, y_o).mean(axis=1)
        metrics["o_delta_top1"] = (metrics["o_top1_count"] - metrics["o_pre_top1_count"]) / m
        metrics["o_delta_margin"] = metrics["o_margin_mean"] - metrics["o_pre_margin_mean"]
    for name, array in metrics.items():
        _finite(array, name)
    return metrics


@torch.inference_mode()
def probe(keys, write_ids, write_labels, targets, r1_start, encoding, rule, eta,
          rho8, same, before, after):
    """Check one actual late write and bucket its observed effects on O keys.

    ``rho8`` is the signed integer Gram numerator [B, N, N] and ``same`` is
    the [B, N/2] pair-template flag. The first six buckets are partner then
    nonpartner, each in negative/zero/positive order; the last two are
    partner same/opposed. Each sum triplet is score-change norm, squared
    error change, and margin change. Counts/sums have shapes [B, 8] and
    [B, 8, 3]; empty bucket means must be handled by the caller. Returned
    scalar maxima are absolute residuals, checked at rtol=0, atol=1e-10.
    """
    if r1_start is None:
        raise ValueError("the first-step probe is only defined for late order")
    raw, ids, labels, goals = _inputs(keys, write_ids, write_labels, targets, r1_start)
    batch, n_keys, _ = raw.shape
    m = n_keys // 2
    alpha = _step_size(rule, eta)
    before = _scores(before, (batch, n_keys, D_VALUE), "before")
    after = _scores(after, before.shape, "after")
    rho8 = np.asarray(rho8)
    if rho8.shape != (batch, n_keys, n_keys) or not np.issubdtype(rho8.dtype, np.integer):
        raise ValueError("rho8 must be an integer Gram array of shape [B, N, N]")
    same = np.asarray(same)
    if same.shape != (batch, m) or same.dtype != np.bool_:
        raise ValueError("same must be a boolean array of shape [B, N/2]")

    rows = np.arange(batch)
    written = ids[:, r1_start]
    units = rho8[rows, :, written]
    rho = units.astype(np.float64) / 8
    value = _ONE_HOT[labels[:, r1_start]]
    pre_self = before[rows, written]
    a = value - pre_self if rule == "delta" else value
    scaled_rho = alpha * rho
    predicted_change = scaled_rho[..., None] * a[:, None, :]
    actual_change = after - before
    errors = {}

    def check(name, actual, expected):
        err = float(np.max(np.abs(actual - expected)))
        if not np.isfinite(err) or err > PROBE_ATOL:
            raise AssertionError(f"A2 probe {name}: max absolute error {err:.6g} > {PROBE_ATOL:g}")
        errors[name] = err

    with torch.autocast(device_type="cpu", enabled=False):
        normalized = _encoded(raw, encoding)
        written_t = _tensor(written)
        step_key = normalized[torch.arange(batch, device="cpu"), written_t]
        normalized_rho = torch.bmm(normalized, step_key.unsqueeze(-1)).squeeze(-1).numpy()
        check("rho", rho, normalized_rho)
        if alpha == 1.0:
            a1_after = append_readout(_tensor(before), _tensor(rho), written_t, _tensor(value),
                                      rule=rule).numpy()
            check("a1_append", after, a1_after)
    check("score_increment", actual_change, predicted_change)
    if rule == "delta":
        # A zero write key skips the update rather than shrinking its residual.
        self_scale = np.where(rho[rows, written] == 0, 1.0, 1.0 - alpha)
        check("delta_self_residual", after[rows, written] - value,
              self_scale[:, None] * (pre_self - value))

    old_y = goals[:, :m]
    pre_o, post_o = before[:, :m], after[:, :m]
    old_residual = pre_o - _ONE_HOT[old_y]
    post_residual = post_o - _ONE_HOT[old_y]
    norm = np.linalg.norm(actual_change[:, :m], axis=-1)
    se_change = np.square(post_residual).sum(axis=-1) - np.square(old_residual).sum(axis=-1)
    pre_margin = _margin(pre_o, old_y)
    margin_change = _margin(post_o, old_y) - pre_margin
    old_scaled_rho = scaled_rho[:, :m]
    check("norm", norm, np.abs(old_scaled_rho) * np.linalg.norm(a, axis=-1)[:, None])
    check("squared_error", se_change,
          2 * old_scaled_rho * (old_residual * a[:, None, :]).sum(axis=-1)
          + np.square(old_scaled_rho) * np.square(a).sum(axis=-1)[:, None])
    check("margin", margin_change, _margin(pre_o + predicted_change[:, :m], old_y) - pre_margin)

    partner = np.arange(m)[None, :] == (written - m)[:, None]
    old_units = units[:, :m]
    signs = (old_units < 0, old_units == 0, old_units > 0)
    masks = [group & sign for group in (partner, ~partner) for sign in signs]
    masks.extend((partner & same, partner & ~same))
    counts = np.stack([mask.sum(axis=1, dtype=np.int64) for mask in masks], axis=1)
    effects = np.stack((norm, se_change, margin_change), axis=-1)
    sums = np.stack([np.where(mask[..., None], effects, 0).sum(axis=1) for mask in masks], axis=1)
    return counts, _finite(sums, "probe bucket sums"), errors
