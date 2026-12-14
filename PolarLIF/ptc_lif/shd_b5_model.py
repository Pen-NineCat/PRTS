"""B5 gate-source separation: identical reset, alternate detached sign cues."""

import math
from itertools import repeat

import numpy as np
import torch
from torch import Tensor, nn

from .neuron import PTCLIFOutput, _SignedSpike


SIGNED_GATES = ("spike_sign", "residual_sign")
GATES = ("shared", "event", *SIGNED_GATES)
RESETS = ("standard", "mixed")
MASK_SEED = 20261207
TRAIN_SPLIT_TAG = 0
TEST_SPLIT_TAG = 1
MASK_RULE = (
    "PCG64(SeedSequence([20261207,split_tag,sample_id])); "
    "split_tag=0(train source incl. validation),1(test source); "
    "Generator.integers(0,2,size=(steps,channels),dtype=uint8,endpoint=False); "
    "sample-major [N,T,C]"
)


def make_masks(ids, *, split_tag: int, steps: int = 140, channels: int = 128) -> np.ndarray:
    """Generate the fixed binary NumPy uint8 masks in original ID order [N,T,C]."""
    if (not isinstance(split_tag, (int, np.integer)) or isinstance(split_tag, bool)
            or split_tag not in (TRAIN_SPLIT_TAG, TEST_SPLIT_TAG)):
        raise ValueError("split_tag must identify the train (0) or test (1) source")
    for name, size in (("steps", steps), ("channels", channels)):
        if type(size) is not int or size < 1:
            raise ValueError(f"{name} must be a positive integer")
    ids = np.asarray(ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("ids must be a one-dimensional integer sequence")
    if np.any(ids < 0) or np.any(ids > np.iinfo(np.int64).max):
        raise ValueError("ids must be nonnegative int64 values")

    masks = np.empty((len(ids), steps, channels), dtype=np.uint8)
    for row, sample_id in zip(masks, ids):
        seed = np.random.SeedSequence([MASK_SEED, int(split_tag), int(sample_id)])
        rng = np.random.Generator(np.random.PCG64(seed))
        row[:] = rng.integers(0, 2, size=row.shape, dtype=np.uint8, endpoint=False)
    return masks


class _MirrorResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: Tensor, mask: Tensor, spike: Tensor) -> Tensor:
        # Exact FP32 sign flip, not a multiply-and-add STE (the detached
        # correction -2 * residual can overflow even for finite residuals).
        return torch.where(mask & (spike != 0), -residual, residual)

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, None, None]:
        # Prescribed identity VJP through the reset, with no saved tensors.
        return grad, None, None


def _retention(spike: Tensor, voltage: Tensor, a: Tensor, f: Tensor,
               d: Tensor | None, gate: str) -> Tensor:
    fired = spike.abs()
    logit = a + f * fired
    if d is not None:
        voltage = voltage.detach()
        if gate == "spike_sign":
            sign = spike * (voltage != 0)
        else:
            sign = fired * voltage.sign()
        logit = logit + d * sign
    return logit.sigmoid()


class B5Neuron(nn.Module):
    """Integrate [T,...,channels] currents with fresh state on every call.

    In mixed mode a same-shape, same-device bool or binary uint8 mask is
    required. Standard mode takes no mask. A gate override is only valid
    between the two signed gates; it does not replace or modify parameters.
    """

    def __init__(self, channels: int, gate: str, reset: str) -> None:
        super().__init__()
        if type(channels) is not int or channels < 1:
            raise ValueError("channels must be a positive integer")
        if gate not in GATES:
            raise ValueError(f"unknown B5 gate: {gate!r}")
        if reset not in RESETS:
            raise ValueError(f"unknown B5 reset: {reset!r}")
        self.channels = channels
        self.gate = gate
        self.reset = reset
        self.a = nn.Parameter(torch.full((channels,), math.log(0.8 / 0.2)))
        self.register_parameter("f", None if gate == "shared" else nn.Parameter(torch.zeros(channels)))
        self.register_parameter("d", nn.Parameter(torch.zeros(channels)) if gate in SIGNED_GATES else None)

    def _resolve_gate(self, gate: str | None) -> str:
        if gate is None or gate == self.gate:
            return self.gate
        if self.gate not in SIGNED_GATES or gate not in SIGNED_GATES:
            raise ValueError("only the two signed B5 gates can be swapped")
        return gate

    def _parameters_as(self, dtype: torch.dtype) -> tuple[Tensor, Tensor | None, Tensor | None]:
        return (self.a.to(dtype=dtype),
                None if self.f is None else self.f.to(dtype=dtype),
                None if self.d is None else self.d.to(dtype=dtype))

    def retention(self, previous_spike: Tensor, previous_voltage: Tensor, *,
                  gate: str | None = None) -> Tensor:
        """Compute one step's retention from a fixed previous state (for replay)."""
        gate = self._resolve_gate(gate)
        a, f, d = self._parameters_as(previous_voltage.dtype)
        if f is None:
            return a.sigmoid().expand_as(previous_voltage)
        return _retention(previous_spike.detach(), previous_voltage, a, f, d, gate)

    def forward(self, currents: Tensor, mask: Tensor | None = None, *,
                gate: str | None = None) -> PTCLIFOutput:
        return self._integrate(currents, mask, self._resolve_gate(gate), keep_trace=True)

    def _integrate(self, currents: Tensor, mask: Tensor | None, gate: str, *,
                   keep_trace: bool) -> PTCLIFOutput | Tensor:
        if currents.ndim < 2 or currents.shape[-1] != self.channels:
            raise ValueError("currents must have shape [T, ..., channels]")
        if not currents.is_floating_point():
            raise TypeError("currents must be a floating-point tensor")
        if self.reset == "standard":
            if mask is not None:
                raise ValueError("standard reset takes no mask")
        else:
            if not isinstance(mask, Tensor) or mask.shape != currents.shape or mask.device != currents.device:
                raise ValueError("mixed reset requires a mask with the same shape and device as currents")
            if mask.dtype not in (torch.bool, torch.uint8):
                raise TypeError("B5 mask must be bool or binary uint8")
        if not currents.shape[0]:
            return PTCLIFOutput(currents, currents, currents) if keep_trace else currents

        a, f, d = self._parameters_as(currents.dtype)
        shared_beta = a.sigmoid() if f is None else None
        voltage = currents.new_zeros(currents.shape[1:])
        previous_spike = torch.zeros_like(voltage)
        # Convert uint8 once (bool is a no-op); no per-step device sync.
        masks = repeat(None) if mask is None else mask.to(dtype=torch.bool).unbind(0)
        pre_reset, post_reset, spikes = [], [], []
        for current, step_mask in zip(currents.unbind(0), masks):
            beta = shared_beta if f is None else _retention(previous_spike, voltage, a, f, d, gate)
            potential = beta * voltage + current
            spike = _SignedSpike.apply(potential)
            previous_spike = spike.detach()
            residual = potential - previous_spike
            voltage = residual if step_mask is None else _MirrorResidual.apply(residual, step_mask, previous_spike)
            if keep_trace:
                pre_reset.append(potential)
                post_reset.append(voltage)
            spikes.append(spike)

        spikes = torch.stack(spikes)
        if not keep_trace:
            return spikes
        return PTCLIFOutput(torch.stack(pre_reset), torch.stack(post_reset), spikes)


class B5Classifier(nn.Module):
    """B1-shaped projection and signed mean readout around an isolated B5 neuron."""

    def __init__(self, config) -> None:
        super().__init__()
        # Match the B1 paired initialization exactly and leave caller RNG alone.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            self.input = nn.Linear(config.channels, config.hidden, bias=False, dtype=torch.float32)
            self.neuron = B5Neuron(config.hidden, config.gate, config.reset).float()
            self.head = nn.Linear(config.hidden, config.classes, dtype=torch.float32)
            generator = torch.Generator(device="cpu").manual_seed(config.seed)
            nn.init.xavier_uniform_(self.input.weight, gain=config.gain, generator=generator)
            nn.init.xavier_uniform_(self.head.weight, generator=generator)
            nn.init.zeros_(self.head.bias)

    def forward(self, inputs: Tensor, mask: Tensor | None = None, *, return_spikes: bool = False,
                gate: str | None = None) -> Tensor | tuple[Tensor, Tensor]:
        currents = self.input(inputs)
        # Training only consumes spikes; do not stack two extra [T,B,C] tensors.
        spikes = self.neuron._integrate(currents, mask, self.neuron._resolve_gate(gate), keep_trace=False)
        logits = self.head(spikes.mean(dim=0))
        return (logits, spikes) if return_spikes else logits

    def trace(self, inputs: Tensor, mask: Tensor | None = None, *,
              gate: str | None = None) -> tuple[Tensor, PTCLIFOutput]:
        currents = self.input(inputs)
        return currents, self.neuron(currents, mask, gate=gate)
