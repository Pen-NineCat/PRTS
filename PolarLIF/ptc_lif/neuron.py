"""Signed spiking neuron with decay conditioned on the previous spike."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn


class PTCLIFOutput(NamedTuple):
    """Time-major pre-reset potentials, post-reset potentials, and signed spikes."""

    pre_reset: Tensor
    post_reset: Tensor
    spikes: Tensor


class _SignedSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, potential: Tensor) -> Tensor:
        ctx.save_for_backward(potential)
        return (potential >= 1).to(potential.dtype) - (potential <= -1).to(
            potential.dtype
        )

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        (potential,) = ctx.saved_tensors
        # Both thresholds contribute positively to d(spike)/d(potential).
        positive = (1 - (potential - 1).abs() / 0.5).clamp_min(0)
        negative = (1 - (potential + 1).abs() / 0.5).clamp_min(0)
        return grad_output * (positive + negative)


class PTCLIF(nn.Module):
    """Integrate floating-point currents of shape ``[T, ..., channels]``.

    ``shared`` learns one retention logit per channel; ``event`` adds a
    firing offset. ``polarity`` adds a signed offset, while ``magnitude``
    gates its extra firing offset by the previous residual magnitude.
    ``magnitude_calibrated`` uses fixed per-channel (center, scale) buffers
    on log1p residual magnitude. Each call starts at zero per sample. ``soft``
    subtracts the signed spike; ``hard`` zeros the potential on a spike.
    """

    def __init__(
        self, channels: int, variant: str = "shared", *, reset: str = "soft",
        gate_calibration: tuple[Tensor, Tensor] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(channels, int) or isinstance(channels, bool) or channels < 1:
            raise ValueError("channels must be a positive integer")
        if variant not in ("shared", "event", "polarity", "magnitude", "magnitude_calibrated"):
            raise ValueError(f"unknown PTCLIF variant: {variant!r}")
        if (variant == "magnitude_calibrated") != (gate_calibration is not None):
            raise ValueError("gate_calibration is required only for magnitude_calibrated")
        if reset not in ("soft", "hard"):
            raise ValueError("reset must be 'soft' or 'hard'")

        self.channels = channels
        self.variant = variant
        self.reset = reset
        self.a = nn.Parameter(torch.full((channels,), math.log(0.8 / 0.2)))
        self.register_parameter(
            "f", None if variant == "shared" else nn.Parameter(torch.zeros(channels))
        )
        self.register_parameter(
            "d",
            nn.Parameter(torch.zeros(channels))
            if variant in ("polarity", "magnitude", "magnitude_calibrated")
            else None,
        )
        if gate_calibration is not None:
            if len(gate_calibration) != 2:
                raise ValueError("expected (center, scale) calibration")
            m, h = (torch.as_tensor(value, dtype=torch.float32, device=self.a.device)
                    .detach().clone() for value in gate_calibration)
            if (m.shape != (channels,) or h.shape != (channels,)
                    or not m.isfinite().all() or not h.isfinite().all()
                    or (m < 0).any() or (h < 0.25).any()):
                raise ValueError("invalid per-channel calibration")
            self.register_buffer("gate_m", m)
            self.register_buffer("gate_h", h)

    def _calibrated_gate(self, voltage: Tensor) -> Tensor:
        z = voltage.detach().abs().log1p()
        return ((z - self.gate_m.to(dtype=z.dtype)) / self.gate_h.to(dtype=z.dtype)).tanh()

    def forward(self, currents: Tensor) -> PTCLIFOutput:
        if currents.ndim < 2 or currents.shape[-1] != self.channels:
            raise ValueError("currents must have shape [T, ..., channels]")
        if not currents.is_floating_point():
            raise TypeError("currents must be a floating-point tensor")
        if currents.shape[0] == 0:
            return PTCLIFOutput(currents, currents, currents)

        a = self.a.to(dtype=currents.dtype)
        f = self.f.to(dtype=currents.dtype) if self.f is not None else None
        d = self.d.to(dtype=currents.dtype) if self.d is not None else None
        # Select the new recurrence once; keep the other variants' loop unchanged.
        if self.variant == "magnitude":
            return self._forward_magnitude(currents, a, f, d)
        if self.variant == "magnitude_calibrated":
            return self._forward_calibrated(currents, a, f, d)

        shared_beta = a.sigmoid() if f is None else None
        voltage = currents.new_zeros(currents.shape[1:])
        previous_spike = torch.zeros_like(voltage)
        pre_reset, post_reset, spikes = [], [], []

        for current in currents.unbind(0):
            if f is None:
                beta = shared_beta
            else:
                logit = a + f * previous_spike.abs()
                if d is not None:
                    logit = logit + d * previous_spike
                beta = logit.sigmoid()

            potential = beta * voltage + current
            spike = _SignedSpike.apply(potential)
            # The discrete gate and reset are fixed in backward, not the voltage.
            previous_spike = spike.detach()
            if self.reset == "soft":
                voltage = potential - previous_spike
            else:
                voltage = potential.masked_fill(previous_spike != 0, 0)

            pre_reset.append(potential)
            post_reset.append(voltage)
            spikes.append(spike)

        return PTCLIFOutput(
            torch.stack(pre_reset), torch.stack(post_reset), torch.stack(spikes)
        )

    def _forward_calibrated(
        self, currents: Tensor, a: Tensor, f: Tensor | None, d: Tensor | None
    ) -> PTCLIFOutput:
        assert f is not None and d is not None
        voltage = currents.new_zeros(currents.shape[1:])
        previous_spike = torch.zeros_like(voltage)
        pre_reset, post_reset, spikes = [], [], []
        for current in currents.unbind(0):
            fired = previous_spike.abs()
            gate = self._calibrated_gate(voltage)
            beta = (a + f * fired + d * fired * gate).sigmoid()
            potential = beta * voltage + current
            spike = _SignedSpike.apply(potential)
            previous_spike = spike.detach()
            if self.reset == "soft":
                voltage = potential - previous_spike
            else:
                voltage = potential.masked_fill(previous_spike != 0, 0)
            pre_reset.append(potential)
            post_reset.append(voltage)
            spikes.append(spike)
        return PTCLIFOutput(torch.stack(pre_reset), torch.stack(post_reset), torch.stack(spikes))

    def _forward_magnitude(
        self, currents: Tensor, a: Tensor, f: Tensor | None, d: Tensor | None
    ) -> PTCLIFOutput:
        assert f is not None and d is not None
        voltage = currents.new_zeros(currents.shape[1:])
        previous_spike = torch.zeros_like(voltage)
        pre_reset, post_reset, spikes = [], [], []

        for current in currents.unbind(0):
            fired = previous_spike.abs()
            # Only the gate reads a detached residual, not the voltage update.
            gate = 2 * voltage.detach().abs().clamp_max(1) - 1
            logit = a + f * fired + d * fired * gate
            potential = logit.sigmoid() * voltage + current
            spike = _SignedSpike.apply(potential)
            previous_spike = spike.detach()
            if self.reset == "soft":
                voltage = potential - previous_spike
            else:
                voltage = potential.masked_fill(previous_spike != 0, 0)

            pre_reset.append(potential)
            post_reset.append(voltage)
            spikes.append(spike)

        return PTCLIFOutput(
            torch.stack(pre_reset), torch.stack(post_reset), torch.stack(spikes)
        )
