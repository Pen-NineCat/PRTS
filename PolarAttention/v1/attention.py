"""Dense PA0 reference attention, with reusable hard projection quantization."""

from __future__ import annotations

import math
from typing import TypedDict

import torch
from PolarEncoder.v0.model import quantize
from torch import Tensor, nn
from torch.nn import functional as F

_HARD_MODES = ("binary", "magnitude", "signed")
_MAPPINGS = ("pow2_l1", "max_gap2", "softmax")
_FLOAT_DTYPES = (torch.float32, torch.float64)
_MIN_THETA = 0.001
_MIN_INITIAL_THETA = 0.002
_RATE_TARGET = 0.20


class QuantizerStats(TypedDict):
    """Detached tensors of shape ``[*groups]``, with int64 counts.

    Negative-tail fields are raw threshold probes, including for binary (where
    that tail contributes neither events nor a surrogate derivative).
    """

    pos: Tensor
    neg: Tensor
    event: Tensor
    near_pos: Tensor
    near_neg: Tensor
    tie_pos: Tensor
    tie_neg: Tensor
    denominator: Tensor
    theta: Tensor
    window: Tensor


def check_mask(mask: Tensor, B: int, L: int, device: torch.device) -> None:
    """Require a boolean [B,L] mask on the data device and a key per sample."""
    if mask.shape != (B, L) or mask.dtype != torch.bool:
        raise ValueError("valid_mask must be bool [B,L] and match the input")
    if mask.device != device:
        raise ValueError("valid_mask and input must be on the same device")
    if not mask.numel() or not mask.any(dim=1).all().item():
        raise ValueError("each input sample must contain at least one valid token")


def _positive_int(value: int) -> bool:
    return type(value) is int and value > 0


def _inverse_softplus(x: Tensor) -> Tensor:
    return x + (-torch.expm1(-x)).log()


@torch.no_grad()
def _quantizer_stats(
    u: Tensor, valid: Tensor, theta: Tensor, window: Tensor, mode: str
) -> QuantizerStats:
    """Measure last-axis entries on flattened groups [G,N]."""
    bound, h = theta.reshape(-1, 1), window.reshape(-1, 1)

    def count(entries: Tensor) -> Tensor:
        return (entries & valid).sum(dim=-1, dtype=torch.int64).reshape(theta.shape)

    pos, neg = count(u > bound), count(u < -bound)
    return {
        "pos": pos,
        "neg": neg,
        "event": pos if mode == "binary" else pos + neg,
        "near_pos": count((u - bound).abs() < h),
        "near_neg": count((u + bound).abs() < h),
        "tie_pos": count(u == bound),
        "tie_neg": count(u == -bound),
        "denominator": valid.sum(dtype=torch.int64).expand_as(theta).clone(),
        "theta": theta.detach().clone(),
        "window": window.detach().clone(),
    }


class HardQuantizer(nn.Module):
    """One learnable symmetric threshold and one fixed window per group.

    For ``shape=(T,)`` the input is [T,B,L,C]; for ``shape=(T,H)`` it is
    [T,B,H,L,C]. The two outputs are hard codes and differentiable hard events.
    """

    def __init__(self, shape: tuple[int, ...], mode: str):
        super().__init__()
        if not isinstance(shape, tuple) or len(shape) not in (1, 2) or not all(map(_positive_int, shape)):
            raise ValueError("quantizer shape must be (T,) or (T,H) with positive dimensions")
        if mode not in _HARD_MODES:
            raise ValueError(f"unknown hard quantization mode: {mode!r}")
        self.shape, self.mode = shape, mode
        self.rho = nn.Parameter(_inverse_softplus(torch.full(shape, 1 - _MIN_THETA)))
        self.register_buffer("window", torch.full(shape, 0.5))

    @property
    def theta(self) -> Tensor:
        return _MIN_THETA + F.softplus(self.rho)

    def _check_values(self, values: Tensor, name: str) -> None:
        if (values.ndim != len(self.shape) + 1 or values.shape[:-1] != self.shape
                or not values.shape[-1] or values.device.type != "cpu"
                or not values.is_floating_point() or values.requires_grad):
            raise ValueError(f"{name} must be a nonempty detached floating-point CPU tensor [*shape,N]")
        if not torch.isfinite(values).all().item():
            raise ValueError(f"{name} must be finite")

    @torch.no_grad()
    def fit_values(self, values: Tensor, *, reference: Tensor | None = None) -> QuantizerStats:
        """Fit using packed valid CPU values. Only the RMS window uses reference."""
        self._check_values(values, "values")
        if reference is not None:
            self._check_values(reference, "reference")
        else:
            reference = values
        values, reference = values.flatten(0, -2), reference.flatten(0, -2)
        rank = (values.shape[-1] - 1) * 0.8
        lower, upper = math.floor(rank), math.ceil(rank)
        frac = rank - lower
        thetas, windows = [], []
        for row, ref in zip(values.unbind(), reference.unbind(), strict=True):
            tail = row if self.mode == "binary" else row.abs()
            lo = tail.kthvalue(lower + 1).values.double()
            if upper > lower:
                hi = tail.kthvalue(upper + 1).values.double()
                lo = lo * (1 - frac) + hi * frac
            thetas.append(lo.clamp_min(_MIN_INITIAL_THETA))

            # Scaling before squaring also handles finite, large FP64 values.
            ref = ref.double()
            scale = ref.abs().amax()
            rms = (ref / torch.where(scale > 0, scale, 1)).square().mean().sqrt() * scale
            windows.append(0.5 * rms.clamp_min(0.01))

        rho = _inverse_softplus(torch.stack(thetas).reshape(self.shape) - _MIN_THETA).to(self.rho)
        window = torch.stack(windows).reshape(self.shape).to(self.window)
        # Inversion and parameter storage can round an initial threshold at the
        # floor down; round rho upward in just that case, without clamping theta.
        floor = torch.full_like(rho, _MIN_INITIAL_THETA)
        below_floor = (_MIN_THETA + F.softplus(rho)) < floor
        rho = torch.where(below_floor, torch.nextafter(rho, torch.full_like(rho, torch.inf)), rho)
        if not (torch.isfinite(rho).all() & torch.isfinite(window).all()).item():
            raise ValueError("calibration does not fit in the quantizer dtype")
        self.rho.copy_(rho)
        self.window.copy_(window)
        return _quantizer_stats(
            values, torch.ones(values.shape[-1], dtype=torch.bool), self.theta.cpu(), self.window.cpu(), self.mode
        )

    def forward(
        self, u: Tensor, mask: Tensor, *, diagnostics: bool = False
    ) -> tuple[Tensor, Tensor, QuantizerStats | None]:
        if len(self.shape) == 1:
            if u.ndim != 4 or u.shape[0] != self.shape[0]:
                raise ValueError("u must be [T,B,L,C] with matching T")
            flat = u
        else:
            if u.ndim != 5 or (u.shape[0], u.shape[2]) != self.shape:
                raise ValueError("u must be [T,B,H,L,C] with matching T and H")
            flat = u.transpose(1, 2).flatten(0, 1)

        theta = self.theta
        codes, events = quantize(flat, mask, theta.flatten(), self.window.flatten(), self.mode)
        stats = None
        if diagnostics:
            valid = mask[..., None].expand(-1, -1, flat.shape[-1]).reshape(-1)
            stats = _quantizer_stats(flat.flatten(1), valid, theta, self.window, self.mode)
        if len(self.shape) == 2:
            codes = codes.unflatten(0, self.shape).transpose(1, 2)
            events = events.unflatten(0, self.shape).transpose(1, 2)
        return codes, events, stats


def _check_score_range(mapping: str, head_width: int, length: int, dtype: torch.dtype) -> None:
    # Head-width bounds keep all permitted hard dot products exact. For the
    # pow2 row scale, int64 accumulation and conversion to fp64 stay exact up
    # to 2**53, including the integer (s - 1) passed to frexp.
    exact_integer = 2**24 if dtype == torch.float32 else 2**53
    if mapping == "pow2_l1" and (head_width > exact_integer or head_width * length > 2**53):
        raise ValueError("pow2_l1 hard score/row accumulator range is unsupported")
    if mapping == "max_gap2" and head_width > (62 if dtype == torch.float32 else 510):
        raise ValueError("max_gap2 head width may produce subnormal weights in this dtype")


def weight_rows(scores: Tensor, legal: Tensor, mapping: str, head_width: int) -> Tensor:
    """Map the last axis of float scores. ``legal`` is a broadcastable bool mask.

    Illegal entries are strictly ignored (including NaN/Inf); legal entries
    must be finite. Empty rows have zero weights and zero score gradient.
    """
    if mapping not in _MAPPINGS:
        raise ValueError(f"unknown weight mapping: {mapping!r}")
    if not _positive_int(head_width):
        raise ValueError("head_width must be a positive integer")
    if not scores.ndim or scores.dtype not in _FLOAT_DTYPES:
        raise ValueError("scores must be FP32 or FP64 with a key axis")
    if legal.dtype != torch.bool or legal.device != scores.device:
        raise ValueError("legal must be boolean and on the scores device")
    try:
        legal = torch.broadcast_to(legal, scores.shape)
    except RuntimeError as exc:
        raise ValueError("legal must broadcast to scores") from exc
    _check_score_range(mapping, head_width, scores.shape[-1], scores.dtype)
    safe = scores.masked_fill(~legal, 0)
    with torch.no_grad():
        good = torch.isfinite(safe).all()
        if mapping != "softmax":
            good = good & (safe.abs() <= head_width).all()
        if mapping == "pow2_l1":
            good = good & (safe == safe.trunc()).all()
        if not good.item():
            raise ValueError("legal scores must be finite and within the mapping's score domain")
    if not scores.shape[-1]:
        return safe
    if mapping == "pow2_l1":
        with torch.no_grad():
            mass = safe.to(torch.int64).abs().sum(dim=-1, keepdim=True)
            # For nonnegative integer n, frexp(n).exponent == n.bit_length().
            _, exponent = torch.frexp((mass.clamp_min_(1) - 1).double())
            denominator = torch.exp2(exponent.to(scores.dtype))
        return safe / denominator
    has_keys = legal.any(dim=-1, keepdim=True)
    if mapping == "max_gap2":
        maximum = safe.masked_fill(~legal, -torch.inf).amax(dim=-1, keepdim=True)
        maximum = torch.where(has_keys, maximum, 0)
        exponent = (safe - maximum - 1).masked_fill(~legal, -torch.inf)
        return torch.exp2(exponent)
    logits = (safe / math.sqrt(head_width)).masked_fill(~legal, -torch.inf)
    logits = torch.where(has_keys, logits, 0)
    return torch.softmax(logits, dim=-1).masked_fill(~legal, 0)


def _check_dense_precision(x: Tensor) -> None:
    if torch.is_autocast_enabled(x.device.type):
        raise ValueError("PA0 reference attention does not support autocast")
    if x.dtype == torch.float32 and torch.get_float32_matmul_precision() != "highest":
        raise ValueError("PA0 reference attention requires full FP32 matmul precision (no TF32)")


@torch.no_grad()
def _mixing_stats(
    scores: Tensor, weights: Tensor, context: Tensor, legal: Tensor,
    q: Tensor, k: Tensor, qk_mode: str,
) -> dict:
    """Return replay traces and additive aggregates per (slot, head).

    ``legal_pairs`` counts token pairs; ``legal_product_coordinates`` adds
    the channel dimension and is the denominator for coordinate products.
    ``coactive_pairs`` counts pairs sharing at least one active coordinate.
    ``coactive_products`` counts all their active coordinate products. Only
    signed mode reports ``same_products``/``opposite_products`` (counts for
    the actual codes, not estimates from the quantizers' marginal raw tails).
    ``empty_rows`` counts queries without legal keys; ``zero_score_rows``
    excludes those queries. Bucket moments are sums, with denominators
    ``rows`` (ordinary moments) and ``nonzero_weight_rows`` (entropy in nats
    of normalized absolute weights). Cancellation is ``sum(abs(w)) -
    abs(sum(w))``. A zero denominator represents an unmeasured mean (NA).
    """
    legal_expanded = legal[None, :, None].expand_as(scores)
    key_count = legal.sum(dim=-1)[None, :, None].expand_as(scores[..., 0])
    valid_rows = key_count > 0
    zero_score = ~(scores != 0).any(dim=-1)  # score trace is already zeroed at illegal pairs

    def sum_rows(entries: Tensor) -> Tensor:
        return entries.sum(dim=(1, 3), dtype=torch.int64)

    def sum_pairs(entries: Tensor) -> Tensor:
        return entries.sum(dim=(1, 3, 4), dtype=torch.int64)

    pairs = sum_pairs(legal_expanded)
    result = {
        "scores": scores.detach(),
        "weights": weights.detach(),
        "legal": legal.detach(),
        "legal_pairs": pairs,
        "legal_product_coordinates": pairs * q.shape[-1],
        "score_pos": sum_pairs(scores > 0),
        "score_neg": sum_pairs(scores < 0),
        "score_zero": sum_pairs((scores == 0) & legal_expanded),
        "valid_rows": sum_rows(valid_rows),
        "empty_rows": sum_rows(~valid_rows),
        "zero_score_rows": sum_rows(zero_score & valid_rows),
        "coactive_pairs": None,
        "coactive_products": None,
        "same_products": None,
        "opposite_products": None,
    }
    if qk_mode != "continuous":
        coactive = ((q.abs() @ k.abs().transpose(-2, -1)).to(torch.int64)
                    .masked_fill_(~legal_expanded, 0))
        result["coactive_pairs"] = sum_pairs(coactive > 0)
        result["coactive_products"] = sum_pairs(coactive)
        if qk_mode == "signed":
            opposite = (coactive - scores.to(torch.int64)) // 2
            result["same_products"] = sum_pairs(coactive - opposite)
            result["opposite_products"] = sum_pairs(opposite)

    abs_weight = weights.double().abs()
    l1 = abs_weight.sum(dim=-1)
    cancellation = (l1 - weights.sum(dim=-1, dtype=torch.float64).abs()).clamp_min_(0)
    peak = abs_weight.amax(dim=-1)
    probabilities = abs_weight / torch.where(l1 > 0, l1, 1)[..., None]
    entropy = -torch.special.xlogy(probabilities, probabilities).sum(dim=-1)
    abs_ctx = context.double().abs()
    scale = abs_ctx.amax(dim=-1, keepdim=True)
    rms = (abs_ctx / torch.where(scale > 0, scale, 1)).square().mean(dim=-1).sqrt() * scale.squeeze(-1)
    buckets = {}
    for label, selected in (
        ("1", key_count == 1), ("2-7", (key_count >= 2) & (key_count <= 7)),
        ("8-31", (key_count >= 8) & (key_count <= 31)), ("32+", key_count >= 32),
    ):
        def moment(x: Tensor) -> Tensor:
            return x.masked_fill(~selected, 0).sum(dim=(1, 3))

        buckets[label] = {
            "rows": sum_rows(selected),
            "zero_score_rows": sum_rows(selected & zero_score),
            "nonzero_weight_rows": sum_rows(selected & (l1 > 0)),
            "l1_sum": moment(l1),
            "cancellation_sum": moment(cancellation),
            "max_abs_weight_sum": moment(peak),
            "context_rms_sum": moment(rms),
            "abs_weight_entropy_sum": moment(entropy),
        }
    result["buckets"] = buckets
    return result


class PolarAttention(nn.Module):
    """Shared QKV and output projections for independent encoding slots.

    ``forward`` diagnostics contain detached ``q``, ``k``, ``v`` (the actual
    mix inputs), ``context`` (before the output projection), ``q_stats``,
    ``k_stats`` and ``mixing``. The latter is the same structure as the mix
    diagnostics, including masked scores, weights and the [B,L,L] legal mask.
    """

    def __init__(self, width: int, heads: int, steps: int, *, qk_mode: str, mapping: str):
        super().__init__()
        if not all(map(_positive_int, (width, heads, steps))) or width % heads:
            raise ValueError("dimensions must be positive and heads must divide width")
        if qk_mode not in (*_HARD_MODES, "continuous") or mapping not in _MAPPINGS:
            raise ValueError(f"unknown Q/K mode or mapping: {qk_mode!r}, {mapping!r}")
        if qk_mode == "continuous" and mapping != "softmax":
            raise ValueError("continuous Q/K requires softmax")
        self.width, self.heads, self.steps, self.head_width = width, heads, steps, width // heads
        self.qk_mode, self.mapping = qk_mode, mapping
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.q_quantizer = HardQuantizer((steps, heads), qk_mode) if qk_mode != "continuous" else None
        self.k_quantizer = HardQuantizer((steps, heads), qk_mode) if qk_mode != "continuous" else None

    def project(self, x: Tensor, valid_mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project pre-normalized [T,B,L,d] input to [T,B,H,L,d_h] Q/K/V."""
        weight = self.qkv.weight
        if (x.ndim != 4 or x.shape[0] != self.steps or x.shape[-1] != self.width
                or x.dtype not in _FLOAT_DTYPES or x.dtype != weight.dtype or x.device != weight.device):
            raise ValueError("x must be FP32 or FP64 [T,B,L,d] matching the attention dimensions/device/dtype")
        check_mask(valid_mask, x.shape[1], x.shape[2], x.device)
        _check_dense_precision(x)
        if not torch.isfinite(x).all().item():
            raise ValueError("attention input must be finite, including PAD")
        invalid = ~valid_mask[None, :, :, None]
        projected = self.qkv(x.masked_fill(invalid, 0)).masked_fill(invalid, 0)
        if not torch.isfinite(projected).all().item():
            raise ValueError("Q/K/V projection must be finite")
        q, k, v = projected.unflatten(-1, (3, self.heads, self.head_width)).permute(3, 0, 1, 4, 2, 5)
        return q, k, v

    def fit_calibration(self, u_q_values: Tensor, u_k_values: Tensor) -> dict[str, QuantizerStats | None]:
        """Calibrate separate Q/K thresholds and windows from packed per-head inputs."""
        if self.q_quantizer is None:
            return {"q": None, "k": None}
        return {"q": self.q_quantizer.fit_values(u_q_values), "k": self.k_quantizer.fit_values(u_k_values)}

    def mix(
        self, q: Tensor, k: Tensor, v: Tensor, valid_mask: Tensor, *, causal: bool, diagnostics: bool = False
    ) -> tuple[Tensor, dict | None]:
        """Replay supplied Q/K codes and V without either learned projection."""
        if (q.ndim != 5 or q.shape[0] != self.steps or q.shape[2] != self.heads
                or q.shape[-1] != self.head_width or q.dtype not in _FLOAT_DTYPES
                or any(x.shape != q.shape or x.dtype != q.dtype or x.device != q.device for x in (k, v))):
            raise ValueError("q, k and v must share FP32 or FP64 [T,B,H,L,d_h] dimensions/device/dtype")
        if type(causal) is not bool:
            raise ValueError("causal must be boolean")
        length = q.shape[-2]
        check_mask(valid_mask, q.shape[1], length, q.device)
        _check_dense_precision(q)
        _check_score_range(self.mapping, self.head_width, length, q.dtype)
        if self.qk_mode != "continuous" and self.head_width > (2**24 if q.dtype == torch.float32 else 2**53):
            raise ValueError("hard dot product may not be exact in this dtype")
        with torch.no_grad():
            if not (torch.isfinite(q).all() & torch.isfinite(k).all() & torch.isfinite(v).all()).item():
                raise ValueError("q, k and v must be finite, including PAD")
        invalid = ~valid_mask[None, :, None, :, None]
        q, k, v = (x.masked_fill(invalid, 0) for x in (q, k, v))
        with torch.no_grad():
            if self.qk_mode != "continuous":
                def codes_ok(x: Tensor) -> Tensor:
                    active = (x == 0) | (x == 1)
                    return ((active | (x == -1)) if self.qk_mode == "signed" else active).all()

                if not (codes_ok(q) & codes_ok(k)).item():
                    raise ValueError("valid Q/K entries must be codes from the configured hard alphabet")
        legal = valid_mask[:, :, None] & valid_mask[:, None, :]
        if causal:
            positions = torch.arange(length, device=q.device)
            legal = legal & (positions[:, None] >= positions)
        legal_broadcast = legal[None, :, None]
        scores = (q @ k.transpose(-2, -1)).masked_fill(~legal_broadcast, 0)
        weights = weight_rows(scores, legal_broadcast, self.mapping, self.head_width)
        context = (weights @ v).masked_fill(~legal_broadcast.any(dim=-1, keepdim=True), 0)
        if not torch.isfinite(context).all().item():
            raise ValueError("attention context must be finite")
        stats = _mixing_stats(scores, weights, context, legal, q, k, self.qk_mode) if diagnostics else None
        return context, stats

    def forward(
        self, x: Tensor, valid_mask: Tensor, *, causal: bool = False, diagnostics: bool = False
    ) -> tuple[Tensor, Tensor, dict | None]:
        u_q, u_k, v = self.project(x, valid_mask)
        q_stats = k_stats = None
        if self.q_quantizer is None:
            q, k = u_q, u_k
            rate_loss = x.new_zeros(())
        else:
            q, q_events, q_stats = self.q_quantizer(u_q, valid_mask, diagnostics=diagnostics)
            k, k_events, k_stats = self.k_quantizer(u_k, valid_mask, diagnostics=diagnostics)
            denominator = valid_mask.sum() * self.head_width

            def rate_loss_for(events: Tensor) -> Tensor:
                rate = events.sum(dim=(1, 3, 4)) / denominator
                return (rate - _RATE_TARGET).abs().mean()

            rate_loss = (rate_loss_for(q_events) + rate_loss_for(k_events)) * 0.5
        context, mixing = self.mix(q, k, v, valid_mask, causal=causal, diagnostics=diagnostics)
        mixed = self.out(context.transpose(2, 3).flatten(3)).masked_fill(~valid_mask[None, :, :, None], 0)
        if not torch.isfinite(mixed).all().item():
            raise ValueError("attention output must be finite")
        stats = None
        if diagnostics:
            stats = {
                "q": q.detach(), "k": k.detach(), "v": v.detach(), "context": context.detach(),
                "q_stats": q_stats, "k_stats": k_stats, "mixing": mixing,
            }
        return mixed, rate_loss, stats
