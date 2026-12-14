"""PE9: adapt a common signed-binary prefix, with matched binary suffix resets."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor

from .frozen_probe_model import DEEP_INITIAL_THETA, DEEP_WINDOW
from .model import PolarClassifier, QuantizationStats, _rate_loss
from .runner import Job

AdaptiveArm = Literal['FS', 'FA', 'US', 'UA']
ADAPTIVE_ARMS: tuple[AdaptiveArm, ...] = ('FS', 'FA', 'US', 'UA')
PREFIX_PARAMETER_NAMES = (
    'token_embedding.weight',
    'position_embedding.weight',
    'embed.projection.weight',
    'embed.projection.bias',
    'embed.quantizer.rho',
)
PREFIX_WINDOW_NAME = 'embed.quantizer.window'
PREFIX_STATE_NAMES = (*PREFIX_PARAMETER_NAMES, PREFIX_WINDOW_NAME)
SUFFIX_STATE_NAMES = (
    'block.attn_norm.weight', 'block.attn_norm.bias',
    'block.qkv.weight', 'block.qkv.bias',
    'block.out.weight', 'block.out.bias',
    'block.ff_norm.weight', 'block.ff_norm.bias',
    'block.fc1.weight', 'block.fc1.bias',
    'block.fc2.weight', 'block.fc2.bias',
    'deep_projection.weight', 'deep_projection.bias',
    'deep.rho', 'deep.window',
    'head.weight', 'head.bias',
)
_PREFIX_MODULES = ('token_embedding.', 'position_embedding.', 'embed.')


def _reset_deep(model: PolarClassifier) -> None:
    """Apply PE4's common binary deep initialization, without calibration data."""
    model.deep.set_calibration(torch.full((model.steps,), DEEP_INITIAL_THETA, dtype=torch.float64),
                               torch.full_like(model.deep.window, DEEP_WINDOW))


@dataclass(frozen=True)
class AdaptiveProbeJob:
    """Runner job using a prior SB best model; seed is the shared reader/batch seed.

    PE9 callers use 4200 + source_job.seed. Only the named prefix slice of
    source_state is copied; the old suffix is ignored even if present.
    """

    source_job: Job
    source_state: Mapping[str, Tensor] = field(compare=False, repr=False)
    arm: AdaptiveArm
    seed: int
    epochs: int = 6
    batch_size: int = 64
    regularizer: float = 0.20

    def __post_init__(self) -> None:
        if self.arm not in ADAPTIVE_ARMS:
            raise ValueError(f'Unknown adaptive probe arm: {self.arm!r}')
        if (self.source_job.embed, self.source_job.deep) != ('signed', 'binary'):
            raise ValueError('Adaptive probes require a signed-binary source')

    def _dimensions(self) -> dict[str, int]:
        source = self.source_job
        return dict(steps=source.steps, width=source.width, max_len=source.max_len,
                    heads=source.heads, ff_width=source.ff_width)

    def initial_suffix_state(self, vocab_size: int) -> dict[str, Tensor]:
        """Generate one independent, canonical CPU suffix snapshot to share across arms."""
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            torch.random.default_generator.manual_seed(self.seed)
            fresh = PolarClassifier(vocab_size, 'signed', 'binary', **self._dimensions())
            _reset_deep(fresh)
        state = fresh.state_dict()
        return {name: state[name].clone() for name in SUFFIX_STATE_NAMES}

    def model(self, vocab_size: int, *, suffix_state: Mapping[str, Tensor] | None = None) -> AdaptiveProbeClassifier:
        return AdaptiveProbeClassifier(vocab_size, self, suffix_state=suffix_state)


class AdaptiveProbeClassifier(PolarClassifier):
    """Raw signed prefix in every arm; the suffix consumes signed codes or native events."""

    def __init__(self, vocab_size: int, job: AdaptiveProbeJob, *, suffix_state: Mapping[str, Tensor] | None = None):
        # Same CPU construction/RNG order as PE4. No caller RNG, old suffix, or
        # training state is inherited, and both deep reset tensors are fixed here.
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            torch.random.default_generator.manual_seed(job.seed)
            super().__init__(vocab_size, 'signed', 'binary', **job._dimensions())
            _reset_deep(self)
        self.arm = job.arm
        fresh = self.state_dict()
        parameters = dict(self.named_parameters())
        if (set(fresh) != set(PREFIX_STATE_NAMES + SUFFIX_STATE_NAMES)
                or {name for name in parameters if name.startswith(_PREFIX_MODULES)} != set(PREFIX_PARAMETER_NAMES)
                or PREFIX_WINDOW_NAME not in dict(self.named_buffers())):
            raise RuntimeError('Adaptive probe backbone state does not match the PE9 partition')

        prefix_keys = {name for name in job.source_state if name.startswith(_PREFIX_MODULES)}
        missing, unexpected = set(PREFIX_STATE_NAMES) - prefix_keys, prefix_keys - set(PREFIX_STATE_NAMES)
        if missing or unexpected:
            raise RuntimeError(f'Invalid source prefix: missing {sorted(missing)}, unexpected {sorted(unexpected)}')
        prefix = {name: job.source_state[name] for name in PREFIX_STATE_NAMES}
        for name, tensor in prefix.items():
            if tensor.shape != fresh[name].shape or tensor.dtype != fresh[name].dtype:
                raise RuntimeError(f'Source prefix shape or dtype mismatch: {name}')
        if torch.count_nonzero(prefix['token_embedding.weight'][0]).item():
            raise ValueError('Source token embedding PAD row must be zero')

        if suffix_state is None:
            suffix_state = {name: fresh[name].clone() for name in SUFFIX_STATE_NAMES}
        elif (set(suffix_state) != set(SUFFIX_STATE_NAMES)
              or any(suffix_state[name].dtype != fresh[name].dtype
                     or not torch.equal(suffix_state[name], fresh[name]) for name in SUFFIX_STATE_NAMES)):
            raise ValueError('Shared suffix state must exactly match the canonical PE4 reset')
        # Strict load copies into each arm's own storage. Same dtype/shape checks
        # avoid load_state_dict silently casting any of the source prefix tensors.
        self.load_state_dict({**prefix, **suffix_state}, strict=True)
        for name in PREFIX_PARAMETER_NAMES:
            parameters[name].requires_grad_(self.prefix_trainable)

    @property
    def prefix_trainable(self) -> bool:
        return self.arm in ('US', 'UA')

    def _prefix(self, ids: Tensor, mask: Tensor, *, diagnostics: bool = False,
                ) -> tuple[Tensor, Tensor, QuantizationStats | None]:
        self._check_ids(ids, mask, device=self.token_embedding.weight.device)
        with nullcontext() if self.prefix_trainable else torch.no_grad():
            return self.embed.quantizer(self._embed_u(ids, mask), mask, diagnostics=diagnostics)

    def _consumer(self, raw: Tensor, events: Tensor) -> Tensor:
        # Identical hard values to folding the signed output, but the events
        # path uses separate triangular VJPs even when the hard code is zero.
        return events if self.arm in ('FA', 'UA') else raw

    def prefix_outputs(self, ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Return (signed raw codes, actual suffix input), retaining the graph in U arms."""
        raw, events, _ = self._prefix(ids, mask)
        return raw, self._consumer(raw, events)

    def prefix_raw_events(self, ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Return both native signed quantizer outputs (signed codes, total events)."""
        raw, events, _ = self._prefix(ids, mask)
        return raw, events

    def embed_spikes(self, ids: Tensor, mask: Tensor) -> Tensor:
        """Return the actual suffix input so downstream replay matches forward."""
        return self.prefix_outputs(ids, mask)[1]

    def forward(self, ids: Tensor, valid_mask: Tensor, *, details: bool = False):
        raw, embed_events, embed_stats = self._prefix(ids, valid_mask, diagnostics=details)
        deep, deep_events, deep_stats = self.deep(self._deep_u(self._consumer(raw, embed_events), valid_mask),
                                                 valid_mask, diagnostics=details)
        logits = self._readout(deep, valid_mask)
        valid_tokens = valid_mask.sum()
        loss = _rate_loss(deep_events, valid_tokens)
        if self.prefix_trainable:
            loss = loss + _rate_loss(embed_events, valid_tokens)
        return (logits, loss, {'embed': embed_stats, 'deep': deep_stats}) if details else (logits, loss)

    def calibrate(self, ids_cpu: Tensor, mask_cpu: Tensor, batch_size: int = 64) -> dict[str, dict[str, Tensor]]:
        """Report the common initial deep settings; do not use samples or change either site."""
        return {'deep': {'theta': torch.full((self.steps,), DEEP_INITIAL_THETA, device='cpu'),
                         'window': torch.full((self.steps,), DEEP_WINDOW, device='cpu')}}

    def optimizer_groups(self) -> list[dict]:
        groups = super().optimizer_groups()
        for group in groups:
            group['params'] = [param for param in group['params'] if param.requires_grad]
        return groups
