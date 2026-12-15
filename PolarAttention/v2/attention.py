"""PolarAttn v2: clean, scale-invariant, signed sparse attention operator.

Standalone implementation following Docs/Design/PolarAttn_v2_干净算子设计.md.
Does not modify or depend on frozen v1 weight mappings.
"""

from __future__ import annotations

import math

import torch
from PolarEncoder.v0.model import quantize
from torch import Tensor, nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from PolarAttention.v1.attention import (
    QuantizerStats,
    _check_dense_precision,
    _inverse_softplus,
    _mixing_stats,
    _positive_int,
    _quantizer_stats,
    check_mask,
)

_HARD_MODES = ("binary", "magnitude", "signed")
_QK_MODES = (*_HARD_MODES, "continuous")
_MAPPINGS = (
    "sinh_cosh",
    "softmax",
    "bipolar_softmax",
    "sinh_cosh_pow2",
    "sinh_cosh_pow2_t",
    "sinh_cosh_intshift",
    "exp2_pow2_t",
    "exp2_intshift",
    "polar_diff_pow2_t",
    "polar_diff_intshift",
    "coact_polar_intshift",
)
_POLAR_DIFF_MAPPINGS = ("polar_diff_pow2_t", "polar_diff_intshift")
_INTSHIFT_MAPPINGS = ("sinh_cosh_intshift", "exp2_intshift", "polar_diff_intshift", "coact_polar_intshift")
_FLOAT_DTYPES = (torch.float32, torch.float64)
_MIN_THETA = 0.001
_MIN_INITIAL_THETA = 0.002
_RATE_TARGET = 0.20
_UNIT_RMS_WINDOW = 0.5
_RMS_EPS = 1e-6


def qk_rmsnorm(u: Tensor, valid_mask: Tensor, *, eps: float = _RMS_EPS) -> Tensor:
    """Parameter-free per-head RMSNorm along the last axis for [T,B,H,L,d_h].

    Invalid positions are strictly zeroed before and after normalization so PAD
    tokens have zero value and zero gradient. All-zero valid vectors remain 0
    with finite derivative ``1 / sqrt(eps)``.
    """
    if u.ndim != 5 or u.dtype not in _FLOAT_DTYPES:
        raise ValueError("u must be FP32 or FP64 [T,B,H,L,d_h]")
    if eps <= 0 or not math.isfinite(eps):
        raise ValueError("eps must be finite and positive")
    check_mask(valid_mask, u.shape[1], u.shape[3], u.device)
    invalid = ~valid_mask[None, :, None, :, None]
    masked = u.masked_fill(invalid, 0)
    inv_rms = torch.rsqrt(masked.square().mean(dim=-1, keepdim=True) + eps)
    return (masked * inv_rms).masked_fill(invalid, 0)


class UnitRMSQuantizer(nn.Module):
    """Hard quantizer on RMS-normalized preactivations with fixed window h=0.5.

    Thresholds ``theta = _MIN_THETA + softplus(rho)`` remain in unit-RMS scale
    throughout training and are initialized from the 0.8 quantile of the
    normalized calibration values.
    """

    def __init__(self, shape: tuple[int, ...], mode: str, *, window: float = _UNIT_RMS_WINDOW):
        super().__init__()
        if not isinstance(shape, tuple) or len(shape) not in (1, 2) or not all(map(_positive_int, shape)):
            raise ValueError("quantizer shape must be (T,) or (T,H) with positive dimensions")
        if mode not in _HARD_MODES:
            raise ValueError(f"unknown hard quantization mode: {mode!r}")
        if window <= 0 or not math.isfinite(window):
            raise ValueError("window must be finite and positive")
        self.shape, self.mode = shape, mode
        self.fixed_window = float(window)
        init_theta = 0.84162123 if mode == "binary" else 1.28155157
        self.rho = nn.Parameter(_inverse_softplus(torch.full(shape, init_theta - _MIN_THETA)))
        self.register_buffer("window", torch.full(shape, self.fixed_window))

    @property
    def theta(self) -> Tensor:
        return _MIN_THETA + F.softplus(self.rho)

    def _check_values(self, values: Tensor, name: str) -> None:
        if (
            values.ndim != len(self.shape) + 1
            or values.shape[:-1] != self.shape
            or not values.shape[-1]
            or values.device.type != "cpu"
            or not values.is_floating_point()
            or values.requires_grad
        ):
            raise ValueError(f"{name} must be a nonempty detached floating-point CPU tensor [*shape,N]")
        if not torch.isfinite(values).all().item():
            raise ValueError(f"{name} must be finite")

    @torch.no_grad()
    def fit_values(self, values: Tensor) -> QuantizerStats:
        """Fit per-group thresholds to the 0.8 quantile while keeping window fixed."""
        self._check_values(values, "values")
        flat_vals = values.flatten(0, -2)
        rank = (flat_vals.shape[-1] - 1) * (1.0 - _RATE_TARGET)
        lower, upper = math.floor(rank), math.ceil(rank)
        frac = rank - lower
        thetas = []
        for row in flat_vals.unbind():
            tail = row if self.mode == "binary" else row.abs()
            lo = tail.kthvalue(lower + 1).values.double()
            if upper > lower:
                hi = tail.kthvalue(upper + 1).values.double()
                lo = lo * (1.0 - frac) + hi * frac
            thetas.append(lo.clamp_min(_MIN_INITIAL_THETA))

        rho = _inverse_softplus(torch.stack(thetas).reshape(self.shape) - _MIN_THETA).to(self.rho)
        floor = torch.full_like(rho, _MIN_INITIAL_THETA)
        below_floor = (_MIN_THETA + F.softplus(rho)) < floor
        rho = torch.where(below_floor, torch.nextafter(rho, torch.full_like(rho, torch.inf)), rho)
        if not torch.isfinite(rho).all().item():
            raise ValueError("calibration does not fit in the quantizer dtype")
        self.rho.copy_(rho)
        self.window.fill_(self.fixed_window)
        return _quantizer_stats(
            flat_vals,
            torch.ones(flat_vals.shape[-1], dtype=torch.bool),
            self.theta.cpu(),
            self.window.cpu(),
            self.mode,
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


class _SinhCoshPow2(torch.autograd.Function):
    """Bit-exact pow2-denominator forward with smooth base-2 sinh/cosh backward."""

    @staticmethod
    def forward(ctx, safe_s: Tensor, legal: Tensor) -> Tensor:
        has_keys = legal.any(dim=-1, keepdim=True)
        m = safe_s.abs().masked_fill(~legal, 0).amax(dim=-1, keepdim=True)
        pos_2 = torch.exp2(safe_s - m).masked_fill(~legal, 0)
        neg_2 = torch.exp2(-safe_s - m).masked_fill(~legal, 0)
        num = pos_2 - neg_2
        denom_smooth = (pos_2 + neg_2).sum(dim=-1, keepdim=True)
        safe_denom = denom_smooth.clamp_min(1.0)
        w_smooth = torch.where(has_keys, num / safe_denom, 0.0)
        p_abs = torch.where(has_keys, (pos_2 + neg_2) / safe_denom, 0.0)

        d64 = safe_denom.double()
        mant, exp = torch.frexp(d64)
        ceil_exp = torch.where(mant == 0.5, exp - 1, exp)
        denom_pow2 = torch.exp2(ceil_exp.to(safe_s.dtype))
        w_pow2 = torch.where(has_keys, num / denom_pow2, 0.0)

        ctx.save_for_backward(w_smooth, p_abs, legal)
        return w_pow2

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        w_smooth, p_abs, legal = ctx.saved_tensors
        g = grad_out.masked_fill(~legal, 0)
        dot = (w_smooth * g).sum(dim=-1, keepdim=True)
        grad_s = math.log(2.0) * (p_abs * g - w_smooth * dot)
        grad_s = grad_s.masked_fill(~legal, 0)
        return grad_s, None


class _Exp2Pow2(torch.autograd.Function):
    """Clean row-bounded pow2-shift softmax twin: 2^(s-max) / 2^ceil(log2(sum 2^(s-max))).

    Negative scores suppress irrelevant keys toward 0 (unlike sinh_cosh), while
    strictly bounding row L1 in (0.5, 1.0] for all lengths (fixing v1 max_gap2).
    Backward uses exact smooth base-2 softmax derivative.
    """

    @staticmethod
    def forward(ctx, safe_s: Tensor, legal: Tensor) -> Tensor:
        has_keys = legal.any(dim=-1, keepdim=True)
        m = safe_s.masked_fill(~legal, -torch.inf).amax(dim=-1, keepdim=True)
        m = torch.where(has_keys, m, 0.0)
        exps = torch.exp2(safe_s - m).masked_fill(~legal, 0.0)
        denom_smooth = exps.sum(dim=-1, keepdim=True)
        safe_denom = denom_smooth.clamp_min(1.0)
        p_smooth = torch.where(has_keys, exps / safe_denom, 0.0)

        d64 = safe_denom.double()
        mant, exp = torch.frexp(d64)
        ceil_exp = torch.where(mant == 0.5, exp - 1, exp)
        denom_pow2 = torch.exp2(ceil_exp.to(safe_s.dtype))
        w_pow2 = torch.where(has_keys, exps / denom_pow2, 0.0)

        ctx.save_for_backward(p_smooth, legal)
        return w_pow2

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        p_smooth, legal = ctx.saved_tensors
        g = grad_out.masked_fill(~legal, 0.0)
        dot = (p_smooth * g).sum(dim=-1, keepdim=True)
        grad_s = math.log(2.0) * p_smooth * (g - dot)
        return grad_s.masked_fill(~legal, 0.0), None


def weight_rows_v2(
    scaled_scores: Tensor,
    legal: Tensor,
    mapping: str,
    *,
    diff_lambda: Tensor | None = None,
    coact_scores: Tensor | None = None,
) -> Tensor:
    """Map dimensionless scaled scores along the last axis.

    Illegal entries are strictly ignored (including NaN/Inf) and receive exact
    zero weight and zero gradient. Empty rows (no legal keys) receive zero
    weights and zero gradient.
    """
    if mapping not in _MAPPINGS:
        raise ValueError(f"unknown v2 weight mapping: {mapping!r}")
    if not scaled_scores.ndim or scaled_scores.dtype not in _FLOAT_DTYPES:
        raise ValueError("scaled_scores must be FP32 or FP64 with a key axis")
    if legal.dtype != torch.bool or legal.device != scaled_scores.device:
        raise ValueError("legal must be boolean and on the scores device")
    try:
        legal = torch.broadcast_to(legal, scaled_scores.shape)
    except RuntimeError as exc:
        raise ValueError("legal must broadcast to scaled_scores") from exc

    safe_s = scaled_scores.masked_fill(~legal, 0)
    with torch.no_grad():
        if not torch.isfinite(safe_s).all().item():
            raise ValueError("legal scaled_scores must be finite")
    if not scaled_scores.shape[-1]:
        return safe_s

    has_keys = legal.any(dim=-1, keepdim=True)
    if mapping == "sinh_cosh":
        # Detaching m is exact because d w / d m == 0 identically, and avoids
        # subgradient/tie noise from abs() and amax().
        m = safe_s.detach().abs().masked_fill(~legal, 0).amax(dim=-1, keepdim=True)
        pos_e = torch.exp(safe_s - m).masked_fill(~legal, 0)
        neg_e = torch.exp(-safe_s - m).masked_fill(~legal, 0)
        denom = (pos_e + neg_e).sum(dim=-1, keepdim=True)
        return torch.where(has_keys, (pos_e - neg_e) / denom.clamp_min(1.0), 0.0)

    if mapping == "softmax":
        logits = torch.where(has_keys, safe_s.masked_fill(~legal, -torch.inf), 0.0)
        return torch.softmax(logits, dim=-1).masked_fill(~legal, 0.0)

    if mapping == "bipolar_softmax":
        pos_logits = torch.where(has_keys, safe_s.masked_fill(~legal, -torch.inf), 0.0)
        neg_logits = torch.where(has_keys, (-safe_s).masked_fill(~legal, -torch.inf), 0.0)
        p_pos = torch.softmax(pos_logits, dim=-1).masked_fill(~legal, 0.0)
        p_neg = torch.softmax(neg_logits, dim=-1).masked_fill(~legal, 0.0)
        return 0.5 * (p_pos - p_neg)

    if mapping == "exp2_pow2_t":
        return _Exp2Pow2.apply(safe_s / math.log(2.0), legal)

    if mapping == "exp2_intshift":
        return _Exp2Pow2.apply(safe_s, legal)

    if mapping in _POLAR_DIFF_MAPPINGS:
        lam = 0.15 if diff_lambda is None else diff_lambda
        s_in = (safe_s / math.log(2.0)) if mapping == "polar_diff_pow2_t" else safe_s
        w_pos = _Exp2Pow2.apply(s_in, legal)
        w_neg = _Exp2Pow2.apply(-s_in, legal)
        return (w_pos - lam * w_neg).masked_fill(~legal, 0.0)

    if mapping == "coact_polar_intshift":
        if coact_scores is None:
            raise ValueError("coact_polar_intshift requires coact_scores")
        safe_c = coact_scores.masked_fill(~legal, 0)
        with torch.no_grad():
            if not torch.isfinite(safe_c).all().item():
                raise ValueError("legal coact_scores must be finite")
        p_rel = _Exp2Pow2.apply(safe_c, legal)
        polar_gate = safe_s / (safe_c.clamp_min(0.0) + 1.0)
        return (p_rel * polar_gate).masked_fill(~legal, 0.0)

    if mapping == "sinh_cosh_pow2_t":
        # Temperature-aligned base-2: 2^(s / ln 2) == e^s, isolating pure pow2 ceiling rounding.
        return _SinhCoshPow2.apply(safe_s / math.log(2.0), legal)

    # mapping in ("sinh_cosh_pow2", "sinh_cosh_intshift")
    return _SinhCoshPow2.apply(safe_s, legal)


def score_scale_for(qk_mode: str, head_width: int, *, rate_target: float = _RATE_TARGET) -> float:
    """Return variance-matched score scale tau = r0*sqrt(d_h) (discrete) or sqrt(d_h) (continuous)."""
    if qk_mode not in _QK_MODES:
        raise ValueError(f"unknown Q/K mode: {qk_mode!r}")
    if not _positive_int(head_width):
        raise ValueError("head_width must be a positive integer")
    if rate_target <= 0 or rate_target > 1 or not math.isfinite(rate_target):
        raise ValueError("rate_target must be in (0, 1]")
    root = math.sqrt(head_width)
    return root if qk_mode == "continuous" else rate_target * root


class PolarAttentionV2(nn.Module):
    """PolarAttn v2: QK-RMSNorm + variance-matched scaling + clean signed mappings.

    Zero additional learnable parameters relative to PolarAttention v1.
    """

    def __init__(
        self,
        width: int,
        heads: int,
        steps: int,
        *,
        qk_mode: str,
        mapping: str,
        rate_target: float = _RATE_TARGET,
        rms_eps: float = _RMS_EPS,
        window: float = _UNIT_RMS_WINDOW,
    ):
        super().__init__()
        if not all(map(_positive_int, (width, heads, steps))) or width % heads:
            raise ValueError("dimensions must be positive and heads must divide width")
        if qk_mode not in _QK_MODES or mapping not in _MAPPINGS:
            raise ValueError(f"unknown v2 Q/K mode or mapping: {qk_mode!r}, {mapping!r}")
        self.width = width
        self.heads = heads
        self.steps = steps
        self.head_width = width // heads
        self.qk_mode = qk_mode
        self.mapping = mapping
        self.rate_target = float(rate_target)
        self.rms_eps = float(rms_eps)
        self.score_scale = score_scale_for(qk_mode, self.head_width, rate_target=self.rate_target)

        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.q_quantizer = (
            UnitRMSQuantizer((steps, heads), qk_mode, window=window) if qk_mode != "continuous" else None
        )
        self.k_quantizer = (
            UnitRMSQuantizer((steps, heads), qk_mode, window=window) if qk_mode != "continuous" else None
        )
        # Per-head learnable differential gate lambda_h = sigmoid(diff_logit) in (0, 1),
        # initialized to ~0.15 so training starts near clean key suppression without negative noise.
        if mapping in _POLAR_DIFF_MAPPINGS:
            self.diff_logit = nn.Parameter(torch.full((steps, heads), -1.734601055))
        else:
            self.diff_logit = None

    def project(self, x: Tensor, valid_mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project pre-normalized [T,B,L,d] input to [T,B,H,L,d_h] (u_q_hat, u_k_hat, v).

        Applies parameter-free per-head QK-RMSNorm to Q and K only; V is untouched.
        """
        weight = self.qkv.weight
        if (
            x.ndim != 4
            or x.shape[0] != self.steps
            or x.shape[-1] != self.width
            or x.dtype not in _FLOAT_DTYPES
            or x.dtype != weight.dtype
            or x.device != weight.device
        ):
            raise ValueError("x must be FP32 or FP64 [T,B,L,d] matching the attention dimensions/device/dtype")
        check_mask(valid_mask, x.shape[1], x.shape[2], x.device)
        _check_dense_precision(x)
        if not torch.isfinite(x).all().item():
            raise ValueError("attention input must be finite, including PAD")
        invalid = ~valid_mask[None, :, :, None]
        projected = self.qkv(x.masked_fill(invalid, 0)).masked_fill(invalid, 0)
        if not torch.isfinite(projected).all().item():
            raise ValueError("Q/K/V projection must be finite")
        u_q, u_k, v = projected.unflatten(-1, (3, self.heads, self.head_width)).permute(3, 0, 1, 4, 2, 5)
        u_q_hat = qk_rmsnorm(u_q, valid_mask, eps=self.rms_eps)
        u_k_hat = qk_rmsnorm(u_k, valid_mask, eps=self.rms_eps)
        return u_q_hat, u_k_hat, v

    def fit_calibration(self, u_q_hat_values: Tensor, u_k_hat_values: Tensor) -> dict[str, QuantizerStats | None]:
        """Calibrate Q/K thresholds on packed post-RMSNorm values (windows stay fixed at 0.5)."""
        if self.q_quantizer is None:
            return {"q": None, "k": None}
        return {
            "q": self.q_quantizer.fit_values(u_q_hat_values),
            "k": self.k_quantizer.fit_values(u_k_hat_values),
        }

    def mix(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        valid_mask: Tensor,
        *,
        causal: bool,
        diagnostics: bool = False,
        q_events: Tensor | None = None,
        k_events: Tensor | None = None,
    ) -> tuple[Tensor, dict | None]:
        """Mix supplied Q/K (hard codes or normalized continuous) and V."""
        if (
            q.ndim != 5
            or q.shape[0] != self.steps
            or q.shape[2] != self.heads
            or q.shape[-1] != self.head_width
            or q.dtype not in _FLOAT_DTYPES
            or any(x.shape != q.shape or x.dtype != q.dtype or x.device != q.device for x in (k, v))
        ):
            raise ValueError("q, k and v must share FP32 or FP64 [T,B,H,L,d_h] dimensions/device/dtype")
        if type(causal) is not bool:
            raise ValueError("causal must be boolean")
        length = q.shape[-2]
        check_mask(valid_mask, q.shape[1], length, q.device)
        _check_dense_precision(q)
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

        raw_scores = (q @ k.transpose(-2, -1)).masked_fill(~legal_broadcast, 0)
        eff_scale = 1.0 if self.mapping in _INTSHIFT_MAPPINGS else self.score_scale
        scaled_scores = (raw_scores / eff_scale).masked_fill(~legal_broadcast, 0)

        diff_lam = None
        if self.diff_logit is not None:
            diff_lam = torch.sigmoid(self.diff_logit)[:, None, :, None, None]

        coact_scores = None
        if self.mapping == "coact_polar_intshift":
            qe = q.abs() if q_events is None else q_events.masked_fill(invalid, 0)
            ke = k.abs() if k_events is None else k_events.masked_fill(invalid, 0)
            coact_scores = (qe @ ke.transpose(-2, -1)).masked_fill(~legal_broadcast, 0)

        weights = weight_rows_v2(
            scaled_scores, legal_broadcast, self.mapping, diff_lambda=diff_lam, coact_scores=coact_scores
        )
        context = (weights @ v).masked_fill(~legal_broadcast.any(dim=-1, keepdim=True), 0)
        if not torch.isfinite(context).all().item():
            raise ValueError("attention context must be finite")
        stats = None
        if diagnostics:
            stats = _mixing_stats(raw_scores, weights, context, legal, q, k, self.qk_mode)
            stats["scaled_scores"] = scaled_scores.detach()
            stats["score_scale"] = eff_scale
            if diff_lam is not None:
                stats["diff_lambda"] = diff_lam.detach().reshape(self.steps, self.heads)
        return context, stats

    def forward(
        self,
        x: Tensor,
        valid_mask: Tensor,
        *,
        causal: bool = False,
        diagnostics: bool = False,
    ) -> tuple[Tensor, Tensor, dict | None]:
        u_q_hat, u_k_hat, v = self.project(x, valid_mask)
        q_stats = k_stats = None
        q_events = k_events = None
        if self.q_quantizer is None:
            q, k = u_q_hat, u_k_hat
            rate_loss = x.new_zeros(())
        else:
            q, q_events, q_stats = self.q_quantizer(u_q_hat, valid_mask, diagnostics=diagnostics)
            k, k_events, k_stats = self.k_quantizer(u_k_hat, valid_mask, diagnostics=diagnostics)
            denominator = valid_mask.sum() * self.head_width

            def rate_loss_for(events: Tensor) -> Tensor:
                rate = events.sum(dim=(1, 3, 4)) / denominator
                return (rate - self.rate_target).abs().mean()

            rate_loss = (rate_loss_for(q_events) + rate_loss_for(k_events)) * 0.5

        context, mixing = self.mix(
            q, k, v, valid_mask, causal=causal, diagnostics=diagnostics, q_events=q_events, k_events=k_events
        )
        mixed = self.out(context.transpose(2, 3).flatten(3)).masked_fill(~valid_mask[None, :, :, None], 0)
        if not torch.isfinite(mixed).all().item():
            raise ValueError("attention output must be finite")
        stats = None
        if diagnostics:
            stats = {
                "u_q_hat": u_q_hat.detach(),
                "u_k_hat": u_k_hat.detach(),
                "q": q.detach(),
                "k": k.detach(),
                "v": v.detach(),
                "context": context.detach(),
                "q_stats": q_stats,
                "k_stats": k_stats,
                "mixing": mixing,
            }
        return mixed, rate_loss, stats
