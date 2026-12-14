"""Fixed-state one-step counterfactual for polarity-dependent decay."""

from typing import NamedTuple

import torch
from torch import Tensor

from .neuron import PTCLIF, PTCLIFOutput


class StepReplay(NamedTuple):
    """Time-major factual state and the effect of disabling the signed offset.

    ``retained_on`` and ``retained_off`` are the signed contributions of the
    previous voltage, not the retention rates themselves. ``delta_u`` is the
    on-minus-off difference calculated before adding the current.
    """

    prev_voltage: Tensor
    prev_spike: Tensor
    retained_on: Tensor
    retained_off: Tensor
    delta_u: Tensor
    pre_reset_off: Tensor
    spikes_off: Tensor


@torch.no_grad()
def replay_one_step(neuron: PTCLIF, currents: Tensor, original: PTCLIFOutput) -> StepReplay:
    """Disable only ``d`` at each step, holding the factual state and current fixed.

    ``original`` must come from ``neuron(currents)`` with the same parameters.
    This checks exact reconstruction of the factual pre-reset potential and
    returns detached tensors without changing the neuron or its trajectory.
    """
    if neuron.variant != "polarity" or neuron.f is None or neuron.d is None:
        raise ValueError("one-step replay requires a polarity neuron")
    if currents.ndim < 2 or currents.shape[-1] != neuron.channels:
        raise ValueError("currents must have shape [T, ..., channels]")
    if not currents.is_floating_point():
        raise TypeError("currents must be a floating-point tensor")
    expected_layout = currents.shape, currents.dtype, currents.device
    for name in PTCLIFOutput._fields:
        field = getattr(original, name)
        if (field.shape, field.dtype, field.device) != expected_layout:
            raise ValueError(f"original.{name} must match currents in shape, dtype, and device")

    if currents.shape[0] == 0:
        return StepReplay(*(torch.empty_like(currents) for _ in StepReplay._fields))

    a = neuron.a.detach().to(dtype=currents.dtype)
    f = neuron.f.detach().to(dtype=currents.dtype)
    d = neuron.d.detach().to(dtype=currents.dtype)
    zero = currents.new_zeros((1, *currents.shape[1:]))
    prev_voltage = torch.cat((zero, original.post_reset.detach()[:-1]))
    prev_spike = torch.cat((zero, original.spikes.detach()[:-1]))
    retained_on, retained_off, delta_u, pre_reset_on, pre_reset_off = [], [], [], [], []
    # Use forward's per-step shapes and operation order. A sigmoid over the
    # whole time-major tensor can round differently on CUDA in FP32.
    for current, voltage, spike in zip(
        currents.detach().unbind(0), prev_voltage.unbind(0), prev_spike.unbind(0), strict=True
    ):
        logit_off = a + f * spike.abs()
        beta_on = (logit_off + d * spike).sigmoid()
        beta_off = logit_off.sigmoid()
        on = beta_on * voltage
        off = beta_off * voltage
        retained_on.append(on)
        retained_off.append(off)
        delta_u.append((beta_on - beta_off) * voltage)
        pre_reset_on.append(on + current)
        pre_reset_off.append(off + current)

    if not torch.equal(torch.stack(pre_reset_on), original.pre_reset):
        raise ValueError("one-step replay did not exactly reconstruct original.pre_reset")

    potential_off = torch.stack(pre_reset_off)
    spikes_off = (potential_off >= 1).to(currents.dtype) - (potential_off <= -1).to(currents.dtype)
    return StepReplay(
        prev_voltage,
        prev_spike,
        torch.stack(retained_on),
        torch.stack(retained_off),
        torch.stack(delta_u),
        potential_off,
        spikes_off,
    )
