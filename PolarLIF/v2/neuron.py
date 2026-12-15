"""PolarLIF v2: Persistent subthreshold polarity-dependent dual-time-constant LIF neuron.

Standalone v2 operator — does NOT modify frozen v1 ``ptc_lif/neuron.py`` or ``ptc_lif/__init__.py``.

Mathematical design fixing the three structural defects of v1 ``PTCLIF``:
  1. True persistent dual time constants across 100% of steps (including silent subthreshold steps):
       - ``shared``        (1C params: a):    f(V) = beta * V
       - ``polarity``      (2C params: a, d): f(V) = beta_+ * max(V, 0) + beta_- * min(V, 0)
                                              with beta_+ = sigmoid(a + d), beta_- = sigmoid(a - d)
       - ``magnitude_pwl`` (2C params: a, d): f(V) = beta_lo * clamp(V, -m, m)
                                                   + beta_hi * (V - clamp(V, -m, m))
                                              with beta_lo = sigmoid(a - d), beta_hi = sigmoid(a + d)
                                              (strictly odd-symmetric f(-V) = -f(V), sign-blind equal-param control)
  2. Globally continuous piecewise-linear contraction (zero discontinuity at V = 0 or |V| = m),
     yielding exact unbiased gradients through the decay branch without detaching the gate.
  3. Exact single carry state C_t = f(V_t) (no need to store previous spike s_{t-1}),
     and exact bit-identical reduction to ``shared`` whenever d = 0.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from PolarLIF.v1.neuron import PTCLIFOutput, _SignedSpike

V2_VARIANTS = ("shared", "polarity", "magnitude_pwl", "event", "polarity_latch", "magnitude_pwl_latch")
_LATCH_VARIANTS = ("event", "polarity_latch", "magnitude_pwl_latch")
_POLAR_VARIANTS = ("polarity", "polarity_latch")
_MAG_VARIANTS = ("magnitude_pwl", "magnitude_pwl_latch")


class PolarLIFV2(nn.Module):
    """Integrate floating-point currents of shape ``[T, ..., channels]`` with persistent dual-TC decay.

    Args:
        channels: Number of channels (last dimension of ``currents``).
        variant: One of ``'shared'``, ``'polarity'``, or ``'magnitude_pwl'``.
        reset: ``'soft'`` (default, subtracts detached signed spike) or ``'hard'`` (zeros V on spike).
        init_beta: Initial retention rate (default 0.8 -> ``a = logit(0.8)``); ``d`` starts at 0.
        knee_m: Positive scalar or per-channel ``(channels,)`` knee for ``magnitude_pwl`` (default 0.5).
        keep_trace: If False, ``forward_spikes`` avoids stacking pre/post-reset history tensors.
    """

    def __init__(
        self,
        channels: int,
        variant: str = "shared",
        *,
        reset: str = "soft",
        init_beta: float = 0.8,
        knee_m: float | Tensor = 0.5,
    ) -> None:
        super().__init__()
        if not isinstance(channels, int) or isinstance(channels, bool) or channels < 1:
            raise ValueError("channels must be a positive integer")
        if variant not in V2_VARIANTS:
            raise ValueError(f"unknown PolarLIFV2 variant: {variant!r}")
        if reset not in ("soft", "hard"):
            raise ValueError("reset must be 'soft' or 'hard'")
        if not (0.0 < init_beta < 1.0):
            raise ValueError("init_beta must lie strictly in (0, 1)")

        self.channels = channels
        self.variant = variant
        self.reset = reset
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
        """Return ``(beta_pos_or_hi, beta_neg_or_lo)`` of shape ``(channels,)``.

        When ``has_latch`` is True and ``fired=True``, includes the firing-latch offset ``+ f``.
        """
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
        """Apply one-step continuous piecewise-linear contraction to ``voltage``."""
        if self.variant in ("shared", "event"):
            return beta_pos_or_hi * voltage
        if self.variant in _POLAR_VARIANTS:
            return beta_pos_or_hi * voltage.clamp_min(0.0) + beta_neg_or_lo * voltage.clamp_max(0.0)
        # magnitude_pwl / magnitude_pwl_latch: strictly odd-symmetric f(-V) = -f(V), continuous at +-m, smooth at 0.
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

        # Precompute time-invariant branches when no firing latch f is present
        fixed_b1, fixed_b2 = (None, None) if self.has_latch else self.branch_retentions(dtype=currents.dtype)

        voltage = currents.new_zeros(currents.shape[1:])
        previous_fired = torch.zeros_like(voltage) if self.has_latch else None
        pre_reset: list[Tensor] = []
        post_reset: list[Tensor] = []
        spikes: list[Tensor] = []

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
            spike = _SignedSpike.apply(potential)
            detached_spike = spike.detach()
            if self.has_latch:
                previous_fired = detached_spike.abs()
            if self.reset == "soft":
                voltage = potential - detached_spike
            else:
                voltage = potential.masked_fill(detached_spike != 0, 0.0)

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
