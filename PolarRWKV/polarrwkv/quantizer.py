"""PolarLIF v3 full-support unit-area spike quantizers for PolarRWKV.

Reuses ``PolarLIF/ptc_lif/neuron_v3.py`` read-only without modifying any frozen files.
Provides unified continuous / signed {-1,0,+1} / binary {0,+1} / magnitude {0,+1}
quantization with zero-dead-zone smooth surrogate gradients, synchronized firing-event
rate regularization, and exact quantile step-0 rate calibration.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("PolarLIF", "PolarAttention", "PolarEncoder"):
    _p = str(_REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ptc_lif.neuron_v3 import (  # noqa: E402
    V3_SURROGATES,
    _kernel_pair,
    signed_event,
    signed_spike,
    surrogate_spike_grad,
)

POWER_MODES = ("spot", "pot")
QUANT_MODES = ("continuous", "signed", "binary", "binary_sq", "magnitude", *POWER_MODES)
RATE_TARGET = 0.20
ACTIVE_TARGET = 0.40
_MIN_THETA = 0.001
_MIN_INIT_THETA = 0.05


def resolve_surrogate(surrogate: str, mode: str) -> str:
    """Resolve ``'mode_matched'`` to the empirically optimal surrogate per spike mode.

    Based on the L=4 2x2 X-crossover law on PolarRWKV-7:
      - ``binary`` / ``binary_sq`` (single-tail): ``'atan'`` eliminates the negative-half dead zone.
      - ``signed`` / ``magnitude`` (symmetric): ``'tri_unit'`` eliminates silent-band dual-peak noise.
    """
    if surrogate == "mode_matched":
        return "atan" if mode in ("binary", "binary_sq", "pot") else "tri_unit"
    return surrogate


def _inverse_softplus(y: Tensor) -> Tensor:
    y = y.clamp_min(1e-6)
    return torch.where(y > 20.0, y, torch.log(torch.expm1(y)))


def stdnorm_last(x: Tensor, valid_mask: Tensor | None = None, *, eps: float = 1e-5) -> Tensor:
    """Parameter-free zero-mean unit-std normalization along the last dimension.

    For exact/near-zero silent vectors (``var <= 1e-6``, e.g. when a sparse spiking layer
    emits all zeros at ``t = 0``), falls back to unit scale ``1.0`` so full-support v3
    surrogate gradients pass cleanly at ``O(1)`` instead of exploding by ``1/sqrt(eps) = 316x``.
    """
    var, mean = torch.var_mean(x, dim=-1, correction=0, keepdim=True)
    centered = x - mean
    scale = torch.where(var > 1e-6, torch.rsqrt(var.clamp_min(1e-6) + eps), 1.0)
    out = centered * scale
    if valid_mask is not None:
        mask = valid_mask
        while mask.ndim < out.ndim:
            mask = mask.unsqueeze(-1)
        out = out.masked_fill(~mask, 0.0)
    return out


def rmsnorm_last(x: Tensor, valid_mask: Tensor | None = None, *, eps: float = 1e-5) -> Tensor:
    """Parameter-free unit-RMS normalization along the last dimension with silent-vector safety."""
    ms = x.square().mean(dim=-1, keepdim=True)
    scale = torch.where(ms > 1e-6, torch.rsqrt(ms.clamp_min(1e-6) + eps), 1.0)
    out = x * scale
    if valid_mask is not None:
        mask = valid_mask
        while mask.ndim < out.ndim:
            mask = mask.unsqueeze(-1)
        out = out.masked_fill(~mask, 0.0)
    return out


_MSTEP_SURR_CACHE: dict[tuple, tuple[Tensor, Tensor]] = {}


def _get_mstep_surr_tables(
    device: torch.device,
    dtype: torch.dtype,
    steps: int,
    alpha: float,
    scale: float,
) -> tuple[Tensor, Tensor]:
    """Cached ``(alpha_shifts [T], weights_mat [T, 2])`` for vectorized multi-step surrogate backward."""
    key = (device, dtype, steps, alpha, scale)
    cached = _MSTEP_SURR_CACHE.get(key)
    if cached is not None:
        return cached
    idx = torch.arange(1, steps + 1, device=device, dtype=dtype)
    alpha_shifts = idx * float(alpha)
    w_sq = (2.0 * idx - 1.0) * float(scale)
    w_ev = torch.full((steps,), float(scale) / float(steps), device=device, dtype=dtype)
    weights_mat = torch.stack((w_sq, w_ev), dim=-1)  # [T, 2]
    res = (alpha_shifts, weights_mat)
    _MSTEP_SURR_CACHE[key] = res
    return res


def _tri_disjoint_multi_grad(abs_u: Tensor, steps: int, *, unit_area: bool) -> Tensor:
    """Exact closed-form sum_{m=1}^T tri(|u| - m) for half-width 0.5 disjoint triangles.

    Since triangular peaks at m = 1..T have strictly disjoint supports (m - 0.5, m + 0.5),
    at most one peak is nonzero at any u: the unique nearest integer k = clamp(round(|u|), 1, T).
    Mathematically bit-identical to summing over m = 1..T with zero Python loop.
    """
    k = torch.clamp(torch.round(abs_u), 1.0, float(steps))
    g = (1.0 - (abs_u - k).abs().mul(2.0)).clamp_min(0.0)
    return g.mul(2.0) if unit_area else g


def _pos_kernel(z: Tensor, surrogate: str, alpha: float) -> Tensor:
    """Single-tail positive peak surrogate evaluated at ``z = potential - m`` (no wasted g_neg)."""
    if surrogate == "atan":
        scale = alpha / math.pi
        return scale / (1.0 + (alpha * z).square())
    if surrogate == "tri_unit":
        return (1.0 - z.abs().mul(2.0)).clamp_min(0.0).mul(2.0)
    if surrogate == "tri_raw":
        return (1.0 - z.abs().mul(2.0)).clamp_min(0.0)
    if surrogate == "fast_sigmoid":
        return (0.5 * alpha) / (1.0 + alpha * z.abs()).square()
    raise ValueError(f"unknown surrogate: {surrogate!r}")


class _BinarySpikeV3(torch.autograd.Function):
    """Hard single-tail binary spike ``1[U >= 1]`` using the positive peak of v3 surrogates."""

    @staticmethod
    def forward(ctx, potential: Tensor, surrogate: str, alpha: float) -> Tensor:
        ctx.save_for_backward(potential)
        ctx.surrogate = surrogate
        ctx.alpha = alpha
        return (potential >= 1.0).to(potential.dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (potential,) = ctx.saved_tensors
        g_pos = _pos_kernel(potential - 1.0, ctx.surrogate, ctx.alpha)
        return grad_output * g_pos, None, None


def binary_spike(potential: Tensor, *, surrogate: str = "atan", alpha: float = 2.0) -> Tensor:
    return _BinarySpikeV3.apply(potential, surrogate, float(alpha))


class _MultiSignedSpikeV3(torch.autograd.Function):
    """T-step bipolar integer spike ``sum_{m=1}^T (1[u>=m] - 1[u<=-m]) in {-T..+T}``."""

    @staticmethod
    def forward(ctx, potential: Tensor, steps: int, surrogate: str, alpha: float) -> Tensor:
        ctx.save_for_backward(potential)
        ctx.steps = int(steps)
        ctx.surrogate = surrogate
        ctx.alpha = alpha
        return torch.clamp(torch.trunc(potential), -float(steps), float(steps))

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (potential,) = ctx.saved_tensors
        if ctx.surrogate in ("tri_unit", "tri_raw"):
            g = _tri_disjoint_multi_grad(potential.abs(), ctx.steps, unit_area=(ctx.surrogate == "tri_unit"))
            return grad_output * g, None, None, None
        g = torch.zeros_like(potential)
        for m in range(ctx.steps):
            gp, _ = _kernel_pair(potential - float(m), ctx.surrogate, ctx.alpha)
            _, gn = _kernel_pair(potential + float(m), ctx.surrogate, ctx.alpha)
            g = g + gp + gn
        return grad_output * g, None, None, None


class _MultiSignedEventV3(torch.autograd.Function):
    """Per-step firing rate ``|s| / T`` for T-step bipolar integer spikes."""

    @staticmethod
    def forward(ctx, potential: Tensor, steps: int, surrogate: str, alpha: float) -> Tensor:
        ctx.save_for_backward(potential)
        ctx.steps = int(steps)
        ctx.surrogate = surrogate
        ctx.alpha = alpha
        return torch.clamp(torch.trunc(potential.abs()), 0.0, float(steps)) / float(steps)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (potential,) = ctx.saved_tensors
        if ctx.surrogate in ("tri_unit", "tri_raw"):
            g_abs = _tri_disjoint_multi_grad(potential.abs(), ctx.steps, unit_area=(ctx.surrogate == "tri_unit"))
            return grad_output * (torch.sign(potential) * g_abs / float(ctx.steps)), None, None, None
        g = torch.zeros_like(potential)
        for m in range(ctx.steps):
            gp, _ = _kernel_pair(potential - float(m), ctx.surrogate, ctx.alpha)
            _, gn = _kernel_pair(potential + float(m), ctx.surrogate, ctx.alpha)
            g = g + gp - gn
        return grad_output * (g / float(ctx.steps)), None, None, None


class _MultiSignedSpikeAndEventV3(torch.autograd.Function):
    """Fused T-step bipolar spike & per-step event rate sharing one saved potential and one kernel pass."""

    @staticmethod
    def forward(ctx, potential: Tensor, steps: int, surrogate: str, alpha: float) -> tuple[Tensor, Tensor]:
        ctx.save_for_backward(potential)
        ctx.steps = int(steps)
        ctx.surrogate = surrogate
        ctx.alpha = alpha
        spikes = torch.clamp(torch.trunc(potential), -float(steps), float(steps))
        events = spikes.abs() / float(steps)
        return spikes, events

    @staticmethod
    def backward(ctx, grad_spikes: Tensor, grad_events: Tensor):
        (potential,) = ctx.saved_tensors
        inv_t = 1.0 / float(ctx.steps)
        if ctx.surrogate in ("tri_unit", "tri_raw"):
            g_abs = _tri_disjoint_multi_grad(potential.abs(), ctx.steps, unit_area=(ctx.surrogate == "tri_unit"))
            grad_in = (grad_spikes + (grad_events * inv_t) * torch.sign(potential)) * g_abs
            return grad_in, None, None, None
        if ctx.steps == 1:
            gp = _pos_kernel(potential - 1.0, ctx.surrogate, ctx.alpha)
            gn = _pos_kernel(-potential - 1.0, ctx.surrogate, ctx.alpha)
            grad_in = grad_spikes * (gp + gn) + (grad_events * inv_t) * (gp - gn)
            return grad_in, None, None, None
        alpha = ctx.alpha
        scale = (alpha / math.pi) if ctx.surrogate == "atan" else (0.5 * alpha)
        alpha_shifts, _ = _get_mstep_surr_tables(potential.device, potential.dtype, ctx.steps, alpha, scale)
        ap = (potential * alpha).unsqueeze(-1)
        zp = ap - alpha_shifts
        zn = (-ap) - alpha_shifts
        if ctx.surrogate == "atan":
            gp = torch.reciprocal(1.0 + zp.square()).sum(dim=-1)
            gn = torch.reciprocal(1.0 + zn.square()).sum(dim=-1)
        elif ctx.surrogate == "fast_sigmoid":
            gp = torch.reciprocal((1.0 + zp.abs()).square()).sum(dim=-1)
            gn = torch.reciprocal((1.0 + zn.abs()).square()).sum(dim=-1)
        else:
            raise ValueError(f"unknown surrogate: {ctx.surrogate!r}")
        grad_in = (grad_spikes * (gp + gn) + (grad_events * inv_t) * (gp - gn)) * scale
        return grad_in, None, None, None


class _MultiBinarySpikeV3(torch.autograd.Function):
    """T-step positive integer spike ``sum_{m=1}^T 1[u>=m] in {0..T}`` (or squared ``c^2``)."""

    @staticmethod
    def forward(ctx, potential: Tensor, steps: int, squared: bool, surrogate: str, alpha: float) -> Tensor:
        ctx.save_for_backward(potential)
        ctx.steps = int(steps)
        ctx.squared = bool(squared)
        ctx.surrogate = surrogate
        ctx.alpha = alpha
        c = torch.clamp(torch.floor(potential.clamp_min(0.0)), 0.0, float(steps))
        return c.square() if squared else c

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (potential,) = ctx.saved_tensors
        if (not ctx.squared) and ctx.surrogate in ("tri_unit", "tri_raw"):
            k = torch.clamp(torch.round(potential), 1.0, float(ctx.steps))
            g = (1.0 - (potential - k).abs().mul(2.0)).clamp_min(0.0)
            if ctx.surrogate == "tri_unit":
                g = g.mul(2.0)
            return grad_output * g, None, None, None, None
        g = torch.zeros_like(potential)
        for m in range(ctx.steps):
            gp = _pos_kernel(potential - float(m + 1), ctx.surrogate, ctx.alpha)
            weight = float(2 * m + 1) if ctx.squared else 1.0
            g = g + weight * gp
        return grad_output * g, None, None, None, None


class _MultiBinarySpikeAndEventV3(torch.autograd.Function):
    """Fused T-step positive integer (or squared c^2) spike & per-step event rate c/T."""

    @staticmethod
    def forward(ctx, potential: Tensor, steps: int, squared: bool, surrogate: str, alpha: float) -> tuple[Tensor, Tensor]:
        ctx.save_for_backward(potential)
        ctx.steps = int(steps)
        ctx.squared = bool(squared)
        ctx.surrogate = surrogate
        ctx.alpha = alpha
        c = torch.clamp(torch.floor(potential.clamp_min(0.0)), 0.0, float(steps))
        codes = c.square() if squared else c
        events = c / float(steps)
        return codes, events

    @staticmethod
    def backward(ctx, grad_codes: Tensor, grad_events: Tensor):
        (potential,) = ctx.saved_tensors
        inv_t = 1.0 / float(ctx.steps)
        if ctx.surrogate in ("tri_unit", "tri_raw"):
            k = torch.clamp(torch.round(potential), 1.0, float(ctx.steps))
            g = (1.0 - (potential - k).abs().mul(2.0)).clamp_min(0.0)
            if ctx.surrogate == "tri_unit":
                g = g.mul(2.0)
            if not ctx.squared:
                return (grad_codes + grad_events * inv_t) * g, None, None, None, None
            return (grad_codes * (2.0 * k - 1.0) + grad_events * inv_t) * g, None, None, None, None

        if ctx.steps == 1:
            gp = _pos_kernel(potential - 1.0, ctx.surrogate, ctx.alpha)
            return (grad_codes + grad_events * inv_t) * gp, None, None, None, None

        alpha = ctx.alpha
        scale = (alpha / math.pi) if ctx.surrogate == "atan" else (0.5 * alpha)
        alpha_shifts, weights_mat = _get_mstep_surr_tables(potential.device, potential.dtype, ctx.steps, alpha, scale)
        z = (potential * alpha).unsqueeze(-1) - alpha_shifts
        if ctx.surrogate == "atan":
            gp = torch.reciprocal(1.0 + z.square())
        elif ctx.surrogate == "fast_sigmoid":
            gp = torch.reciprocal((1.0 + z.abs()).square())
        else:
            raise ValueError(f"unknown surrogate: {ctx.surrogate!r}")

        if not ctx.squared:
            g = gp.sum(dim=-1) * scale
            return (grad_codes + grad_events * inv_t) * g, None, None, None, None

        g_pair = torch.matmul(gp, weights_mat)  # [..., 2]: (g_sq, g_lin / T)
        return grad_codes * g_pair[..., 0] + grad_events * g_pair[..., 1], None, None, None, None


def _power_grads(u: Tensor, signed: bool, levels: Tensor, jumps: Tensor,
                 surrogate: str, alpha: float) -> tuple[Tensor, Tensor]:
    """Derivatives w.r.t. scaled potential. Only the first crossing creates an event."""
    z = u.abs() if signed else u
    if surrogate in ("tri_unit", "tri_raw"):
        # Half-width 0.5: only the nearest threshold can contribute.
        m = z.round().clamp(1, levels.numel())
        peak = _pos_kernel(z - m, surrogate, alpha)
        payload_grad = peak * torch.exp2((m - 2).clamp_min(0))
        event_grad = peak * (m == 1)
    else:
        peaks = _pos_kernel(z.unsqueeze(-1) - levels, surrogate, alpha)
        payload_grad = (peaks * jumps).sum(-1)
        event_grad = peaks[..., 0]
    return payload_grad, event_grad * u.sign() if signed else event_grad


class _PowerSpikeAndEvent(torch.autograd.Function):
    """K equally spaced thresholds, one event carrying ±2**(c-1) for c > 0."""

    @staticmethod
    def forward(ctx, u, signed, levels, jumps, surrogate, alpha):
        ctx.save_for_backward(u, levels, jumps)
        ctx.signed, ctx.surrogate, ctx.alpha = signed, surrogate, alpha
        z = u.abs() if signed else u
        count = z.floor().clamp(0, levels.numel())
        events = (count > 0).to(u.dtype)
        codes = torch.exp2(count - 1) * events
        return (codes * u.sign() if signed else codes), events

    @staticmethod
    def backward(ctx, grad_codes, grad_events):
        u, levels, jumps = ctx.saved_tensors
        gs, ge = _power_grads(u, ctx.signed, levels, jumps, ctx.surrogate, ctx.alpha)
        return grad_codes * gs + grad_events * ge, None, None, None, None, None


def multi_signed_spike(potential: Tensor, *, steps: int = 1, surrogate: str = "tri_unit", alpha: float = 2.0) -> Tensor:
    if steps == 1:
        return signed_spike(potential, surrogate=surrogate, alpha=alpha)
    return _MultiSignedSpikeV3.apply(potential, int(steps), surrogate, float(alpha))


def multi_signed_event(potential: Tensor, *, steps: int = 1, surrogate: str = "tri_unit", alpha: float = 2.0) -> Tensor:
    if steps == 1:
        return signed_event(potential, surrogate=surrogate, alpha=alpha)
    return _MultiSignedEventV3.apply(potential, int(steps), surrogate, float(alpha))


def multi_binary_spike(
    potential: Tensor,
    *,
    steps: int = 1,
    squared: bool = False,
    surrogate: str = "atan",
    alpha: float = 2.0,
) -> Tensor:
    if steps == 1 and not squared:
        return binary_spike(potential, surrogate=surrogate, alpha=alpha)
    return _MultiBinarySpikeV3.apply(potential, int(steps), bool(squared), surrogate, float(alpha))


def rate_loss(
    events: Tensor,
    valid_mask: Tensor,
    *,
    target: float = RATE_TARGET,
    ch_balance_weight: float = 0.0,
    all_valid: bool = False,
    inv_valid_tokens: Tensor | None = None,
    events_already_masked: bool = False,
) -> Tensor:
    """Quadratic firing-rate matching loss over valid positions.

    When ``ch_balance_weight > 0``, adds ``ch_balance_weight * Var_c(r_c)`` across
    channels (at ``ch_balance_weight = 1.0``, this equals ``mean_c((r_c - target)^2)``),
    preventing always-on / dead-channel bimodal collapse while preserving exact global rate.
    """
    if all_valid:
        if ch_balance_weight > 0.0:
            ch_rates = events.mean(dim=(0, 1))
            mean_rate = ch_rates.mean()
            return (mean_rate - target).square() + float(ch_balance_weight) * (ch_rates - mean_rate).square().mean()
        return (events.mean() - target).square()

    if events_already_masked and inv_valid_tokens is not None:
        ev_valid = events
        n_ch = events.numel() // max(events.shape[0] * events.shape[1], 1)
        if ch_balance_weight > 0.0:
            ch_rates = ev_valid.sum(dim=(0, 1)) * inv_valid_tokens
            mean_rate = ch_rates.mean()
            return (mean_rate - target).square() + float(ch_balance_weight) * (ch_rates - mean_rate).square().mean()
        mean_rate = ev_valid.sum() * (inv_valid_tokens / float(max(n_ch, 1)))
        return (mean_rate - target).square()

    if events_already_masked:
        ev_valid = events
        denom_bl = valid_mask.sum().clamp_min(1).to(events.dtype)
        n_ch = events.numel() // max(events.shape[0] * events.shape[1], 1)
        mean_rate = ev_valid.sum() / (denom_bl * float(max(n_ch, 1)))
    else:
        mask = valid_mask
        while mask.ndim < events.ndim:
            mask = mask.unsqueeze(-1)
        mask_exp = mask.expand_as(events)
        ev_valid = events.masked_fill(~mask_exp, 0.0)
        denom = mask_exp.sum().clamp_min(1).to(events.dtype)
        mean_rate = ev_valid.sum() / denom
        denom_bl = valid_mask.sum().clamp_min(1).to(events.dtype)
    loss = (mean_rate - target).square()
    if ch_balance_weight > 0.0:
        ch_rates = ev_valid.sum(dim=(0, 1)) / denom_bl
        ch_var = (ch_rates - mean_rate).square().mean()
        loss = loss + float(ch_balance_weight) * ch_var
    return loss


class PolarSpikeQuantizer(nn.Module):
    """Unified stateless quantizer with v3 full-support unit-area surrogate gradients.

    Accepts tensors of shape ``[B, L, C]`` (with ``param_shape=()``) or
    ``[B, L, H, d_h]`` (with ``param_shape=(H,)``).
    """

    def __init__(
        self,
        mode: str = "signed",
        *,
        steps: int = 1,
        param_shape: tuple[int, ...] = (),
        use_center_bias: bool = False,
        surrogate: str = "atan",
        surr_alpha: float = 2.0,
        init_theta: float = 1.28,
        norm: str = "std",
    ) -> None:
        super().__init__()
        if mode not in QUANT_MODES:
            raise ValueError(f"unknown quantizer mode: {mode!r}; expected {QUANT_MODES}")
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        surrogate = resolve_surrogate(surrogate, mode)
        if surrogate not in V3_SURROGATES:
            raise ValueError(f"unknown surrogate: {surrogate!r}")
        if norm not in ("std", "rms", "none"):
            raise ValueError(f"unknown norm: {norm!r}")

        self.mode = mode
        self.steps = int(steps)
        self.rate_target = ACTIVE_TARGET if mode in POWER_MODES else RATE_TARGET
        if mode in POWER_MODES:
            levels = torch.arange(1, self.steps + 1, dtype=torch.float32)
            self.register_buffer("levels", levels, persistent=False)
            self.register_buffer("jumps", torch.exp2((levels - 2).clamp_min(0)), persistent=False)
        self.param_shape = tuple(param_shape)
        self.use_center_bias = bool(use_center_bias) and (mode != "continuous")
        self.surrogate = surrogate
        self.surr_alpha = float(surr_alpha)
        self.norm = norm

        if mode == "continuous":
            self.register_parameter("rho", None)
            self.register_parameter("center_bias", None)
        else:
            init_t = torch.full(self.param_shape, init_theta - _MIN_THETA, dtype=torch.float32)
            self.rho = nn.Parameter(_inverse_softplus(init_t))
            if self.use_center_bias:
                self.center_bias = nn.Parameter(torch.zeros(self.param_shape, dtype=torch.float32))
            else:
                self.register_parameter("center_bias", None)

    @property
    def theta(self) -> Tensor | None:
        if self.rho is None:
            return None
        return _MIN_THETA + F.softplus(self.rho)

    def _normalize(self, x: Tensor, valid_mask: Tensor | None) -> Tensor:
        if self.norm == "std":
            return stdnorm_last(x, valid_mask)
        if self.norm == "rms":
            return rmsnorm_last(x, valid_mask)
        if valid_mask is None:
            return x
        mask = valid_mask
        while mask.ndim < x.ndim:
            mask = mask.unsqueeze(-1)
        return x.masked_fill(~mask, 0.0)

    def _broadcast_param(self, p: Tensor, x: Tensor) -> Tensor:
        if p.ndim == 0:
            return p
        if x.ndim == 3 and p.ndim == 1 and p.shape[0] == x.shape[2]:
            return p[None, None, :]
        if x.ndim == 4 and p.ndim == 1 and p.shape[0] == x.shape[2]:
            return p[None, None, :, None]
        if x.ndim == 4 and p.ndim == 2 and tuple(p.shape) == tuple(x.shape[2:]):
            return p[None, None, :, :]
        raise ValueError(f"cannot broadcast param shape {tuple(p.shape)} to tensor shape {tuple(x.shape)}")

    def _broadcast_theta(self, x: Tensor) -> Tensor:
        th = self.theta
        assert th is not None
        return self._broadcast_param(th, x)

    def forward(
        self,
        x: Tensor,
        valid_mask: Tensor,
        *,
        diagnostics: bool = False,
        all_valid: bool = False,
        invalid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, dict | None]:
        """Return ``(codes, events_or_none, stats_or_none)``."""
        if self.mode == "continuous":
            u_norm = self._normalize(x, None if all_valid else valid_mask)
            return u_norm, None, None

        # Token-wise normalization has zero cross-token interaction; masking ``scaled`` once
        # below zeroes codes, events, and all upstream gradients at invalid positions identically.
        u_norm = self._normalize(x, None)
        u_eff = u_norm - self._broadcast_param(self.center_bias, u_norm) if self.center_bias is not None else u_norm
        scaled = u_eff / self._broadcast_theta(u_norm)
        if not all_valid:
            if invalid_mask is not None:
                invalid = invalid_mask
                while invalid.ndim < scaled.ndim:
                    invalid = invalid.unsqueeze(-1)
            else:
                mask = valid_mask
                while mask.ndim < scaled.ndim:
                    mask = mask.unsqueeze(-1)
                invalid = ~mask
            scaled = scaled.masked_fill(invalid, 0.0)

        if self.mode in POWER_MODES:
            codes, events = _PowerSpikeAndEvent.apply(
                scaled, self.mode == "spot", self.levels, self.jumps, self.surrogate, self.surr_alpha
            )
        elif self.mode == "signed":
            if self.steps == 1 and self.surrogate == "tri_raw":
                codes = signed_spike(scaled, surrogate=self.surrogate, alpha=self.surr_alpha)
                events = signed_event(scaled, surrogate=self.surrogate, alpha=self.surr_alpha)
            else:
                codes, events = _MultiSignedSpikeAndEventV3.apply(scaled, int(self.steps), self.surrogate, float(self.surr_alpha))
        elif self.mode == "binary":
            codes, events = _MultiBinarySpikeAndEventV3.apply(scaled, int(self.steps), False, self.surrogate, float(self.surr_alpha))
        elif self.mode == "binary_sq":
            codes, events = _MultiBinarySpikeAndEventV3.apply(scaled, int(self.steps), True, self.surrogate, float(self.surr_alpha))
        else:  # magnitude
            events = multi_signed_event(scaled, steps=self.steps, surrogate=self.surrogate, alpha=self.surr_alpha)
            codes = events * float(self.steps)

        stats = None
        if diagnostics:
            stats = self._collect_stats(codes, events, scaled, valid_mask)
        return codes, events, stats

    @torch.no_grad()
    def _collect_stats(self, codes: Tensor, events: Tensor, scaled: Tensor, valid_mask: Tensor) -> dict[str, float]:
        mask = valid_mask
        while mask.ndim < codes.ndim:
            mask = mask.unsqueeze(-1)
        valid = mask.expand_as(codes)
        denom = float(valid.sum().item())
        # Power modes emit a single graded event. Legacy events are per-step rates.
        ev = float(events.masked_fill(~valid, 0.0).double().sum().item())
        nz = float(((codes != 0) & valid).sum().item())
        neg = float(((codes < 0) & valid).sum().item())
        if self.mode in POWER_MODES:
            g, _ = _power_grads(scaled, self.mode == "spot", self.levels, self.jumps,
                                self.surrogate, self.surr_alpha)
        elif self.mode in ("binary", "binary_sq"):
            g = torch.zeros_like(scaled)
            for m in range(self.steps):
                gp, _ = _kernel_pair(scaled - float(m), self.surrogate, self.surr_alpha)
                g = g + (float(2 * m + 1) if self.mode == "binary_sq" else 1.0) * gp
        elif self.steps == 1:
            g = surrogate_spike_grad(scaled, surrogate=self.surrogate, alpha=self.surr_alpha)
        else:
            g = torch.zeros_like(scaled)
            for m in range(self.steps):
                gp, _ = _kernel_pair(scaled - float(m), self.surrogate, self.surr_alpha)
                _, gn = _kernel_pair(scaled + float(m), self.surrogate, self.surr_alpha)
                g = g + gp + gn
        z0 = float(((g == 0.0) & valid).sum().item())
        mid = (scaled.abs() < 0.5) & valid
        mid_cnt = float(mid.sum().item())
        mid_g = float(g[mid].double().sum().item()) if mid_cnt > 0 else 0.0
        th = self.theta
        assert th is not None
        stats = {
            "events": ev,
            "nz": nz,
            "neg": neg,
            "denom": denom,
            "steps": float(self.steps),
            "surr_zero_cnt": z0,
            "mid_band_cnt": mid_cnt,
            "mid_band_grad_sum": mid_g,
            "theta_mean": float(th.mean().item()),
        }
        if self.mode in POWER_MODES:
            stats["power_levels"] = float(self.steps)
            stats["steps"] = 1.0  # one emitted event regardless of the exponent
            stats["double_cnt"] = 0.0
        elif self.steps <= 4:
            # For c <= 4 only c=3 (or c²=9) needs two shift-add terms.
            double_code = 9 if self.mode == "binary_sq" else 3
            stats["double_cnt"] = (
                float(((codes.abs() == double_code) & valid).sum().item()) if self.steps >= 3 else 0.0
            )
        return stats

    def _fit_theta_scalar(self, all_v: Tensor, target_rate: float) -> float:
        """Exact quantile (T=1) or monotonic bisection (T>1) so per-step firing rate == target_rate."""
        # Large L8 f2 calibration batches exceed torch.quantile's 2**24 limit.
        # Bisection on the first crossing gives the same rate objective.
        first_only = self.steps == 1 or self.mode in POWER_MODES
        if first_only and all_v.numel() <= 2**24:
            q = 1.0 - target_rate
            return float(torch.quantile(all_v, q).clamp_min(_MIN_INIT_THETA).item())
        t_f = 1.0 if first_only else float(self.steps)
        pos_v = all_v.clamp_min(0.0)

        def eval_step_rate(th: float) -> float:
            return float(torch.clamp(torch.floor(pos_v / th), 0.0, t_f).mean().item()) / t_f

        low, high = 0.1, 4.0
        while eval_step_rate(low) < target_rate and low > _MIN_INIT_THETA:
            low = max(_MIN_INIT_THETA, low * 0.5)
        while eval_step_rate(high) > target_rate and high < 32.0:
            high *= 2.0
        mid = 0.6
        for _ in range(28):
            mid = 0.5 * (low + high)
            if eval_step_rate(mid) > target_rate:
                low = mid
            else:
                high = mid
        return max(mid, _MIN_INIT_THETA)

    @torch.no_grad()
    def fit_values(self, raw_batches: list[tuple[Tensor, Tensor]], *, target_rate: float | None = None) -> float:
        """Calibrate the active fraction for power modes and per-step rate otherwise."""
        if target_rate is None:
            target_rate = self.rate_target
        if self.mode == "continuous" or self.rho is None:
            return 0.0
        if not raw_batches:
            return float(self.theta.mean().item())  # type: ignore[union-attr]

        normed = [self._normalize(x, m) for x, m in raw_batches]
        is_one_sided = self.mode in ("binary", "binary_sq", "pot")
        if self.rho.ndim == 0:
            chunks = []
            for u, m in zip(normed, [b[1] for b in raw_batches]):
                vals = u[m]
                if vals.numel():
                    chunks.append(vals.reshape(-1) if is_one_sided else vals.abs().reshape(-1))
            if not chunks:
                return float(self.theta.mean().item())  # type: ignore[union-attr]
            all_v = torch.cat(chunks, dim=0).float()
            th_val = self._fit_theta_scalar(all_v, target_rate)
            self.rho.copy_(_inverse_softplus(torch.tensor(th_val - _MIN_THETA, dtype=self.rho.dtype, device=self.rho.device)))
            return th_val

        # Per-channel calibration for [B, L, H, d_h] with param_shape=(H, d_h)
        if self.rho.ndim == 2:
            chunks = [u[m].float() for u, m in zip(normed, [b[1] for b in raw_batches]) if m.any()]
            if not chunks:
                return float(self.theta.mean().item())  # type: ignore[union-attr]
            all_u = torch.cat(chunks, dim=0)  # [N, H, d_h]
            if self.center_bias is not None:
                mu = all_u.mean(dim=0)
                self.center_bias.copy_(mu.to(dtype=self.center_bias.dtype, device=self.center_bias.device))
                centered = all_u - mu.unsqueeze(0)
            else:
                centered = all_u
            vals = centered if is_one_sided else centered.abs()
            if self.steps == 1 or self.mode in POWER_MODES:
                q = 1.0 - target_rate
                th_t = torch.quantile(vals, q, dim=0).clamp_min(_MIN_INIT_THETA)
            else:
                H_, D_ = vals.shape[1], vals.shape[2]
                th_t = torch.empty((H_, D_), dtype=torch.float32, device=vals.device)
                for h_ in range(H_):
                    for d_ in range(D_):
                        th_t[h_, d_] = self._fit_theta_scalar(vals[:, h_, d_], target_rate)
            self.rho.copy_(_inverse_softplus(th_t.to(dtype=self.rho.dtype, device=self.rho.device) - _MIN_THETA))
            return float(th_t.mean().item())

        # Per-head calibration for [B, L, H, d_h]
        n_heads = self.rho.shape[0]
        head_thetas = []
        for h in range(n_heads):
            chunks = []
            for u, m in zip(normed, [b[1] for b in raw_batches]):
                vals = u[:, :, h, :][m]
                if vals.numel():
                    chunks.append(vals.reshape(-1) if is_one_sided else vals.abs().reshape(-1))
            if not chunks:
                head_thetas.append(1.28)
            else:
                all_v = torch.cat(chunks, dim=0).float()
                head_thetas.append(self._fit_theta_scalar(all_v, target_rate))
        th_t = torch.tensor(head_thetas, dtype=self.rho.dtype, device=self.rho.device)
        self.rho.copy_(_inverse_softplus(th_t - _MIN_THETA))
        return float(th_t.mean().item())
