"""PolarLIF v3: Full-support unit-area surrogate gradients & reset-free continuous-state LIF.

Standalone v3 operator — does NOT modify frozen v1 (``neuron.py``) or v2 (``neuron_v2.py``).

Builds directly on ``PolarLIFV2``'s globally continuous piecewise-linear contractions while
isolating two orthogonal fixes motivated by LM & SHD diagnostics:
  1. Full-support, unit-area smooth surrogate gradients (``atan`` and ``fast_sigmoid``) that
     eliminate both the ``[-0.5, +0.5]`` zero-gradient polarity watershed dead zone and the
     ``|U| > 1.5`` overshoot dead zone, while normalizing per-threshold integral area to ``1.0``
     and aligning the firing-event surrogate ``signed_event`` with ``signed_spike``.
  2. Reset decoupling (``reset='none'``): keeps the temporal subthreshold state trajectory
     ``H_t = f_beta(H_{t-1}) + I_t`` strictly continuous and reset-free (exact unbiased BPTT,
     naturally soft-clamped when ``beta_hi < beta_lo`` under ``magnitude_pwl``), while emitting
     strict ternary spikes ``s_t in {-1, 0, +1}`` at the readout boundary.

When configured with ``surrogate='tri_raw'`` and ``reset='soft'``, ``PolarLIFV3`` is bit-identical
to ``PolarLIFV2`` in both forward outputs and parameter gradients for clean single-factor ablation.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from PolarLIF.v1.neuron import PTCLIFOutput

V3_VARIANTS = ("shared", "polarity", "magnitude_pwl", "event", "polarity_latch", "magnitude_pwl_latch")
V3_SURROGATES = ("tri_raw", "tri_unit", "atan", "fast_sigmoid")
V3_RESETS = ("soft", "hard", "none")

_LATCH_VARIANTS = ("event", "polarity_latch", "magnitude_pwl_latch")
_POLAR_VARIANTS = ("polarity", "polarity_latch")
_MAG_VARIANTS = ("magnitude_pwl", "magnitude_pwl_latch")
_TRI_HALF_WIDTH = 0.5


def _validate_surrogate(surrogate: str, alpha: float) -> None:
    if surrogate not in V3_SURROGATES:
        raise ValueError(f"unknown surrogate {surrogate!r}; expected one of {V3_SURROGATES}")
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"surr_alpha must be finite and strictly positive, got {alpha!r}")


def _kernel_pair(potential: Tensor, surrogate: str, alpha: float) -> tuple[Tensor, Tensor]:
    """Return ``(g_pos, g_neg)`` evaluated at ``potential - 1`` and ``potential + 1``."""
    z_pos = potential - 1.0
    z_neg = potential + 1.0
    if surrogate == "tri_raw":
        # Exact match to frozen v1/v2 _SignedSpike (each peak has integral area 0.5).
        g_pos = (1.0 - z_pos.abs() / _TRI_HALF_WIDTH).clamp_min(0.0)
        g_neg = (1.0 - z_neg.abs() / _TRI_HALF_WIDTH).clamp_min(0.0)
        return g_pos, g_neg
    if surrogate == "tri_unit":
        # Area-normalized triangular kernel (each peak has integral area 1.0).
        inv_hw = 1.0 / _TRI_HALF_WIDTH
        g_pos = (1.0 - z_pos.abs() * inv_hw).clamp_min(0.0) * inv_hw
        g_neg = (1.0 - z_neg.abs() * inv_hw).clamp_min(0.0) * inv_hw
        return g_pos, g_neg
    if surrogate == "atan":
        # Smooth Cauchy/ATan derivative: phi(z) = alpha / (pi * (1 + (alpha * z)^2)), area = 1.
        scale = alpha / math.pi
        g_pos = scale / (1.0 + (alpha * z_pos).square())
        g_neg = scale / (1.0 + (alpha * z_neg).square())
        return g_pos, g_neg
    if surrogate == "fast_sigmoid":
        # Lightweight full-support kernel: phi(z) = alpha / (2 * (1 + alpha * |z|)^2), area = 1.
        scale = 0.5 * alpha
        g_pos = scale / (1.0 + alpha * z_pos.abs()).square()
        g_neg = scale / (1.0 + alpha * z_neg.abs()).square()
        return g_pos, g_neg
    raise ValueError(f"unknown surrogate: {surrogate!r}")


def surrogate_spike_grad(potential: Tensor, surrogate: str = "atan", alpha: float = 2.0) -> Tensor:
    """Compute ``d(spike)/d(potential) = g_pos(U) + g_neg(U)`` without autograd side effects."""
    _validate_surrogate(surrogate, alpha)
    g_pos, g_neg = _kernel_pair(potential, surrogate, alpha)
    return g_pos + g_neg


def surrogate_event_grad(potential: Tensor, surrogate: str = "atan", alpha: float = 2.0) -> Tensor:
    """Compute ``d(event)/d(potential) = g_pos_unit(U) - g_neg_unit(U)`` for rate regularization.

    For ``tri_raw`` this matches frozen ``polarlif_lm._SignedEvent`` (unit-area triangular peaks).
    For all unit-area kernels it uses the exact same normalized ``(g_pos, g_neg)`` as ``signed_spike``.
    """
    _validate_surrogate(surrogate, alpha)
    eff_surr = "tri_unit" if surrogate == "tri_raw" else surrogate
    g_pos, g_neg = _kernel_pair(potential, eff_surr, alpha)
    return g_pos - g_neg


class _SignedSpikeV3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, potential: Tensor, surrogate: str, alpha: float) -> Tensor:
        ctx.save_for_backward(potential)
        ctx.surrogate = surrogate
        ctx.alpha = alpha
        return (potential >= 1).to(potential.dtype) - (potential <= -1).to(potential.dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (potential,) = ctx.saved_tensors
        g_pos, g_neg = _kernel_pair(potential, ctx.surrogate, ctx.alpha)
        return grad_output * (g_pos + g_neg), None, None


class _SignedEventV3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, potential: Tensor, surrogate: str, alpha: float) -> Tensor:
        ctx.save_for_backward(potential)
        ctx.surrogate = surrogate
        ctx.alpha = alpha
        return ((potential >= 1) | (potential <= -1)).to(potential.dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (potential,) = ctx.saved_tensors
        eff_surr = "tri_unit" if ctx.surrogate == "tri_raw" else ctx.surrogate
        g_pos, g_neg = _kernel_pair(potential, eff_surr, ctx.alpha)
        return grad_output * (g_pos - g_neg), None, None


def signed_spike(potential: Tensor, *, surrogate: str = "atan", alpha: float = 2.0) -> Tensor:
    """Hard ternary spike ``{-1, 0, +1}`` with configurable v3 surrogate gradient."""
    _validate_surrogate(surrogate, alpha)
    return _SignedSpikeV3.apply(potential, surrogate, float(alpha))


def signed_event(potential: Tensor, *, surrogate: str = "atan", alpha: float = 2.0) -> Tensor:
    """Hard firing indicator ``1[|U| >= 1]`` with surrogate gradient aligned to ``signed_spike``."""
    _validate_surrogate(surrogate, alpha)
    return _SignedEventV3.apply(potential, surrogate, float(alpha))


class PolarLIFV3(nn.Module):
    """Persistent dual-TC LIF neuron with v3 smooth surrogates and optional reset decoupling.

    Args:
        channels: Number of channels (last dimension of ``currents``).
        variant: One of ``V3_VARIANTS`` (default ``'shared'``).
        reset: ``'soft'``, ``'hard'``, or ``'none'`` (reset-free continuous state + spiking readout).
        surrogate: ``'atan'`` (default), ``'fast_sigmoid'``, ``'tri_unit'``, or ``'tri_raw'``.
        surr_alpha: Positive sharpness parameter for smooth surrogates (default ``2.0``).
        init_beta: Initial retention rate strictly in ``(0, 1)`` (default ``0.8``).
        knee_m: Positive scalar or per-channel ``(channels,)`` knee for ``magnitude_pwl``.
    """

    def __init__(
        self,
        channels: int,
        variant: str = "shared",
        *,
        reset: str = "none",
        surrogate: str = "atan",
        surr_alpha: float = 2.0,
        init_beta: float = 0.8,
        knee_m: float | Tensor = 0.5,
    ) -> None:
        super().__init__()
        if not isinstance(channels, int) or isinstance(channels, bool) or channels < 1:
            raise ValueError("channels must be a positive integer")
        if variant not in V3_VARIANTS:
            raise ValueError(f"unknown PolarLIFV3 variant: {variant!r}")
        if reset not in V3_RESETS:
            raise ValueError(f"reset must be one of {V3_RESETS}, got {reset!r}")
        _validate_surrogate(surrogate, surr_alpha)
        if not (0.0 < init_beta < 1.0):
            raise ValueError("init_beta must lie strictly in (0, 1)")

        self.channels = channels
        self.variant = variant
        self.reset = reset
        self.surrogate = surrogate
        self.surr_alpha = float(surr_alpha)
        self.has_latch = variant in _LATCH_VARIANTS

        init_a = math.log(init_beta / (1.0 - init_beta))
        self.a = nn.Parameter(torch.full((channels,), init_a))
        self.register_parameter(
            "f",
            nn.Parameter(torch.zeros(channels)) if self.has_latch else None,
        )
        self.register_parameter(
            "d",
            None if variant in ("shared", "event") else nn.Parameter(torch.zeros(channels)),
        )

        if variant in _MAG_VARIANTS:
            m_t = torch.as_tensor(knee_m, dtype=torch.float32)
            if m_t.ndim == 0:
                m_t = m_t.expand(channels).clone()
            else:
                m_t = m_t.detach().clone()
            if m_t.shape != (channels,) or not m_t.isfinite().all() or (m_t <= 0).any():
                raise ValueError("knee_m must be finite and strictly positive with scalar or (channels,) shape")
            self.register_buffer("knee_m", m_t)
        else:
            self.register_buffer("knee_m", None)

    def branch_retentions(self, dtype: torch.dtype | None = None, *, fired: bool = False) -> tuple[Tensor, Tensor]:
        """Return ``(beta_pos_or_hi, beta_neg_or_lo)`` of shape ``(channels,)``."""
        a = self.a if dtype is None else self.a.to(dtype=dtype)
        base = a
        if fired and self.f is not None:
            f = self.f if dtype is None else self.f.to(dtype=dtype)
            base = base + f
        if self.d is None:
            b = base.sigmoid()
            return b, b
        d = self.d if dtype is None else self.d.to(dtype=dtype)
        return (base + d).sigmoid(), (base - d).sigmoid()

    def retain(self, voltage: Tensor, beta_pos_or_hi: Tensor, beta_neg_or_lo: Tensor, knee_m: Tensor | None) -> Tensor:
        """Apply one-step globally continuous piecewise-linear contraction to ``voltage``."""
        if self.variant in ("shared", "event"):
            return beta_pos_or_hi * voltage
        if self.variant in _POLAR_VARIANTS:
            return beta_pos_or_hi * voltage.clamp_min(0.0) + beta_neg_or_lo * voltage.clamp_max(0.0)
        assert knee_m is not None
        inner = torch.clamp(voltage, min=-knee_m, max=knee_m)
        outer = voltage - inner
        return beta_neg_or_lo * inner + beta_pos_or_hi * outer

    def _run(self, currents: Tensor, *, keep_trace: bool) -> PTCLIFOutput | Tensor:
        if currents.ndim < 2 or currents.shape[-1] != self.channels:
            raise ValueError("currents must have shape [T, ..., channels]")
        if not currents.is_floating_point():
            raise TypeError("currents must be a floating-point tensor")
        if currents.shape[0] == 0:
            return PTCLIFOutput(currents, currents, currents) if keep_trace else currents

        a = self.a.to(dtype=currents.dtype)
        f = None if self.f is None else self.f.to(dtype=currents.dtype)
        d = None if self.d is None else self.d.to(dtype=currents.dtype)
        knee_m = None if self.knee_m is None else self.knee_m.to(dtype=currents.dtype)

        fixed_b1, fixed_b2 = (None, None) if self.has_latch else self.branch_retentions(dtype=currents.dtype)

        voltage = currents.new_zeros(currents.shape[1:])
        previous_fired = torch.zeros_like(voltage) if self.has_latch else None
        pre_reset: list[Tensor] = []
        post_reset: list[Tensor] = []
        spikes: list[Tensor] = []

        surrogate = self.surrogate
        alpha = self.surr_alpha
        reset = self.reset

        for current in currents.unbind(0):
            if not self.has_latch:
                assert fixed_b1 is not None and fixed_b2 is not None
                b1, b2 = fixed_b1, fixed_b2
            else:
                assert f is not None and previous_fired is not None
                base = a + f * previous_fired
                if d is None:
                    b1 = base.sigmoid()
                    b2 = b1
                else:
                    b1 = (base + d).sigmoid()
                    b2 = (base - d).sigmoid()

            retained = self.retain(voltage, b1, b2, knee_m)
            potential = retained + current
            spike = _SignedSpikeV3.apply(potential, surrogate, alpha)
            if self.has_latch:
                previous_fired = spike.detach().abs()
            if reset == "none":
                voltage = potential
            elif reset == "soft":
                voltage = potential - spike.detach()
            else:
                voltage = potential.masked_fill(spike.detach() != 0, 0.0)

            spikes.append(spike)
            if keep_trace:
                pre_reset.append(potential)
                post_reset.append(voltage)

        stacked_spikes = torch.stack(spikes)
        if not keep_trace:
            return stacked_spikes
        return PTCLIFOutput(torch.stack(pre_reset), torch.stack(post_reset), stacked_spikes)

    def forward(self, currents: Tensor) -> PTCLIFOutput:
        out = self._run(currents, keep_trace=True)
        assert isinstance(out, PTCLIFOutput)
        return out

    def forward_spikes(self, currents: Tensor) -> Tensor:
        out = self._run(currents, keep_trace=False)
        assert isinstance(out, Tensor)
        return out
