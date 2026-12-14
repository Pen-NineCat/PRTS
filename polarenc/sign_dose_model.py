"""Retain signs in selected slots of a frozen SB checkpoint prefix."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from .frozen_probe_model import FrozenProbeClassifier, ProbeJob
from .runner import Job


@dataclass(frozen=True, kw_only=True)
class DoseJob:
    """Runner-compatible job; signed_slots are zero-based source prefix slots."""

    source_job: Job
    source_state: dict = field(compare=False, repr=False)
    signed_slots: tuple[int, ...]
    seed: int
    epochs: int = 6
    batch_size: int = 64
    regularizer: float = .20

    def __post_init__(self) -> None:
        if (self.source_job.embed, self.source_job.deep) != ('signed', 'binary'):
            raise ValueError('Sign dose requires an SB (signed/binary) source')
        slots = self.signed_slots
        if not isinstance(slots, tuple) or any(type(slot) is not int for slot in slots):
            raise ValueError('signed_slots must be a tuple of integer slot indices')
        if any(left >= right for left, right in zip(slots, slots[1:])):
            raise ValueError('signed_slots must be sorted and unique')
        if any(not 0 <= slot < self.source_job.steps for slot in slots):
            raise ValueError('signed_slots must be in range [0, source_job.steps)')

    def model(self, vocab_size: int) -> SignDoseClassifier:
        # Match ProbeJob's isolated CPU initialization and draw order.
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            torch.random.default_generator.manual_seed(self.seed)
            return SignDoseClassifier(vocab_size, self)


class SignDoseClassifier(FrozenProbeClassifier):
    """Change only the codes passed from the fixed prefix to the binary suffix."""

    def __init__(self, vocab_size: int, job: DoseJob):
        probe = ProbeJob(source_job=job.source_job, source_state=job.source_state, arm='signed',
                         seed=job.seed, epochs=job.epochs, batch_size=job.batch_size, regularizer=job.regularizer)
        super().__init__(vocab_size, probe)
        # Reconstruct from job identity on every load; checkpoints contain no mask.
        mask = torch.tensor([t in job.signed_slots for t in range(self.steps)],
                            dtype=torch.bool, device=self.token_embedding.weight.device)
        self.register_buffer('_signed_mask', mask, persistent=False)

    @torch.no_grad()
    def _prefix(self, ids: Tensor, valid_mask: Tensor, *, diagnostics: bool = False):
        raw, _, stats = super()._prefix(ids, valid_mask, diagnostics=diagnostics)
        consumer = torch.where(self._signed_mask[:, None, None, None], raw, raw.abs())
        return raw, consumer, stats
