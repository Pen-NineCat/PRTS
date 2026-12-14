"""Retrain a matched binary suffix on a fixed embedding checkpoint prefix."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor

from .model import PolarClassifier, _rate_loss
from .runner import Job

ProbeArm = Literal['signed', 'abs', 'mb']
DEEP_INITIAL_THETA = 0.4
DEEP_WINDOW = 0.25
_PREFIX_MODULES = ('token_embedding', 'position_embedding', 'embed')


@dataclass(frozen=True)
class ProbeJob:
    """Runner-compatible job; source_state is the prior checkpoint's best model state."""

    source_job: Job
    source_state: dict[str, Tensor] = field(compare=False, repr=False)
    arm: ProbeArm
    seed: int
    epochs: int = 6
    batch_size: int = 64
    regularizer: float = 0.20

    def __post_init__(self) -> None:
        if self.arm not in ('signed', 'abs', 'mb'):
            raise ValueError(f'Unknown frozen probe arm: {self.arm!r}')
        required = 'magnitude' if self.arm == 'mb' else 'signed'
        if self.source_job.embed != required:
            raise ValueError(f'{self.arm} probe requires a {required} source embedding')

    def model(self, vocab_size: int) -> FrozenProbeClassifier:
        # Isolate CPU initialization from callers and use the same seed and
        # construction order for every arm, regardless of the source seed.
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            torch.random.default_generator.manual_seed(self.seed)
            return FrozenProbeClassifier(vocab_size, self)


class FrozenProbeClassifier(PolarClassifier):
    """Reuse PolarClassifier's suffix; only the prefix and objective differ."""

    def __init__(self, vocab_size: int, job: ProbeJob):
        source = job.source_job
        super().__init__(vocab_size, source.embed, 'binary', steps=source.steps, width=source.width,
                         max_len=source.max_len, heads=source.heads, ff_width=source.ff_width)
        self.arm = job.arm
        for name in _PREFIX_MODULES:
            module = getattr(self, name)
            prefix = name + '.'
            module.load_state_dict({key.removeprefix(prefix): value for key, value in job.source_state.items()
                                    if key.startswith(prefix)})
            module.requires_grad_(False)
        self.deep.set_calibration(torch.full((self.steps,), DEEP_INITIAL_THETA, dtype=torch.float64),
                                  torch.full_like(self.deep.window, DEEP_WINDOW))

    @torch.no_grad()
    def _prefix(self, ids: Tensor, valid_mask: Tensor, *, diagnostics: bool = False):
        self._check_ids(ids, valid_mask, device=self.token_embedding.weight.device)
        raw, _, stats = self.embed.quantizer(self._embed_u(ids, valid_mask), valid_mask, diagnostics=diagnostics)
        consumer = raw.abs() if self.arm == 'abs' else raw
        return raw, consumer, stats

    def prefix_outputs(self, ids: Tensor, valid_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Return (raw checkpoint prefix codes, actual suffix input), both without gradients."""
        raw, consumer, _ = self._prefix(ids, valid_mask)
        return raw, consumer

    def embed_spikes(self, ids: Tensor, mask: Tensor) -> Tensor:
        """Return the codes consumed by the suffix so downstream replay matches forward."""
        return self.prefix_outputs(ids, mask)[1]

    def forward(self, ids: Tensor, valid_mask: Tensor, *, details: bool = False):
        _, consumer, raw_stats = self._prefix(ids, valid_mask, diagnostics=details)
        deep, events, deep_stats = self.deep(self._deep_u(consumer, valid_mask), valid_mask, diagnostics=details)
        logits = self._readout(deep, valid_mask)
        loss = _rate_loss(events, valid_mask.sum())
        # The embed diagnostics describe the source quantizer, not the transform
        # applied afterward. Use prefix_outputs for raw/consumer comparisons.
        return (logits, loss, {'embed': raw_stats, 'deep': deep_stats}) if details else (logits, loss)

    def calibrate(self, ids_cpu: Tensor, mask_cpu: Tensor, batch_size: int = 64) -> dict[str, dict[str, Tensor]]:
        """Report the protocol initialization without using samples or adjusting parameters."""
        return {'deep': {'theta': torch.full((self.steps,), DEEP_INITIAL_THETA, device='cpu'),
                         'window': torch.full((self.steps,), DEEP_WINDOW, device='cpu')}}

    def optimizer_groups(self) -> list[dict]:
        groups = super().optimizer_groups()
        for group in groups:
            group['params'] = [param for param in group['params'] if param.requires_grad]
        return groups
