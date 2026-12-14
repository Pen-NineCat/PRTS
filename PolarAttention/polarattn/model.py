"""The PA0 reference classifier: fixed binary endpoints, configurable Q/K attention."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import HardQuantizer, PolarAttention, check_mask


def _projection_init(module: nn.Linear) -> None:
    nn.init.normal_(module.weight, std=1.0 / math.sqrt(module.in_features))
    nn.init.zeros_(module.bias)


def _valid_values(u: Tensor, mask: Tensor) -> Tensor:
    """Pack in stable sample/token/channel order, retaining quantizer groups."""
    if u.ndim == 4:
        return u[:, mask].flatten(1).cpu()
    if u.ndim == 5:
        return u.permute(0, 2, 1, 3, 4)[:, :, mask].flatten(2).cpu()
    raise ValueError('unsupported calibration shape')


class _PABlock(nn.Module):
    def __init__(self, width: int, heads: int, steps: int, ff_width: int, qk_mode: str, mapping: str):
        super().__init__()
        self.attn_norm = nn.LayerNorm(width)
        self.attn = PolarAttention(width, heads, steps, qk_mode=qk_mode, mapping=mapping)
        self.ff_norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, ff_width)
        self.fc2 = nn.Linear(ff_width, width)

    def forward(self, spikes: Tensor, mask: Tensor, *, causal: bool = False, diagnostics: bool = False):
        mixed, rate, stats = self.attn(self.attn_norm(spikes), mask, causal=causal, diagnostics=diagnostics)
        x = spikes + mixed
        x = x + self.fc2(F.gelu(self.fc1(self.ff_norm(x))))
        return x.masked_fill(~mask[None, :, :, None], 0), rate, stats


class PAClassifier(nn.Module):
    """Fixed binary embedding/readout quantizers around one shared Pre-LN block."""

    def __init__(self, vocab_size: int, *, qk_mode: str, mapping: str, steps: int = 4,
                 width: int = 128, max_len: int = 64, heads: int = 4, ff_width: int = 256):
        super().__init__()
        dims = (vocab_size, steps, width, max_len, heads, ff_width)
        if any(type(dim) is not int or dim < 1 for dim in dims) or vocab_size < 2 or width % heads:
            raise ValueError('invalid classifier dimensions')
        self.steps, self.width, self.max_len, self.heads, self.ff_width = steps, width, max_len, heads, ff_width
        self.qk_mode, self.mapping = qk_mode, mapping
        self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=0)
        self.position_embedding = nn.Embedding(max_len, width)
        nn.init.normal_(self.token_embedding.weight, std=1.0)
        nn.init.normal_(self.position_embedding.weight, std=0.1)
        with torch.no_grad():
            self.token_embedding.weight[0].zero_()
        self.embed_projection = nn.Linear(width, steps * width)
        _projection_init(self.embed_projection)
        self.embed = HardQuantizer((steps,), 'binary')
        self.block = _PABlock(width, heads, steps, ff_width, qk_mode, mapping)
        self.deep_projection = nn.Linear(width, width)
        _projection_init(self.deep_projection)
        self.deep = HardQuantizer((steps,), 'binary')
        self.head = nn.Linear(steps * width, 2)

    def _check_ids(self, ids: Tensor, mask: Tensor, *, device: torch.device) -> None:
        if (not isinstance(ids, Tensor) or ids.ndim != 2 or ids.shape[1] > self.max_len
                or ids.dtype not in (torch.int32, torch.int64) or ids.device != device):
            raise ValueError('ids must be integer [B,L] on the expected device with L <= max_len')
        check_mask(mask, *ids.shape, device)
        valid_ids = ids[mask]
        if not ((valid_ids >= 1) & (valid_ids < self.token_embedding.num_embeddings)).all().item():
            raise ValueError('valid token ids must be in [1,vocab_size)')

    def _embed_u(self, ids: Tensor, mask: Tensor) -> Tensor:
        x = self.token_embedding(ids.masked_fill(~mask, 0)) + self.position_embedding.weight[:ids.shape[1]]
        u = self.embed_projection(x.masked_fill(~mask[:, :, None], 0))
        return u.unflatten(-1, (self.steps, self.width)).permute(2, 0, 1, 3).contiguous()

    def _pad_to_width(self, ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        # Stable GEMM shapes across different visible prefix lengths keep FP32
        # roundoff from turning an exact threshold tie into a hard event.
        padding = self.max_len - ids.shape[1]
        return (F.pad(ids, (0, padding), value=0), F.pad(mask, (0, padding), value=False)) if padding else (ids, mask)

    def _features(self, ids: Tensor, mask: Tensor, *, causal: bool, details: bool):
        self._check_ids(ids, mask, device=self.token_embedding.weight.device)
        length = ids.shape[1]
        ids, mask = self._pad_to_width(ids, mask)
        emb, ef, estats = self.embed(self._embed_u(ids, mask), mask, diagnostics=details)
        block, arate, astats = self.block(emb, mask, causal=causal, diagnostics=details)
        deep, df, dstats = self.deep(self.deep_projection(block), mask, diagnostics=details)
        denom = mask.sum() * self.width
        erate = (ef.sum(dim=(1, 2, 3)) / denom - 0.20).abs().mean()
        drate = (df.sum(dim=(1, 2, 3)) / denom - 0.20).abs().mean()
        if details and length != self.max_len:
            for name in ('q', 'k', 'v', 'context'):
                astats[name] = astats[name][..., :length, :]
            mixing = astats['mixing']
            for name in ('scores', 'weights', 'legal'):
                mixing[name] = mixing[name][..., :length, :length]
            mixing['empty_rows'] = mixing['empty_rows'] - mask.shape[0] * (self.max_len - length)
        deep = deep[:, :, :length]
        stats = ({'embed': estats, 'attention': astats, 'deep': dstats,
                  'embed_codes': emb[:, :, :length].detach(), 'deep_codes': deep.detach()} if details else None)
        return deep, erate + arate + drate, stats

    def token_features(self, ids: Tensor, valid_mask: Tensor, *, causal: bool = False) -> Tensor:
        """Hard features per token, before pooling; used to verify prefix invariance."""
        return self._features(ids, valid_mask, causal=causal, details=False)[0]

    def forward(self, ids: Tensor, valid_mask: Tensor, *, details: bool = False):
        deep, rate, stats = self._features(ids, valid_mask, causal=False, details=details)
        pooled = deep.sum(dim=2) / valid_mask.sum(dim=1)[None, :, None]
        logits = self.head(pooled.transpose(0, 1).flatten(1))
        return (logits, rate, stats) if details else (logits, rate)

    @torch.no_grad()
    def calibrate(self, ids_cpu: Tensor, mask_cpu: Tensor, batch_size: int = 64) -> dict:
        """Use only caller-supplied training-side rows; windows stay frozen after calibration."""
        self._check_ids(ids_cpu, mask_cpu, device=torch.device('cpu'))
        if type(batch_size) is not int or batch_size < 1 or self.token_embedding.weight.dtype != torch.float32:
            raise ValueError('calibration requires a positive batch size and an FP32 model')
        device = self.token_embedding.weight.device

        def batches():
            for start in range(0, len(ids_cpu), batch_size):
                stop = start + batch_size
                yield self._pad_to_width(ids_cpu[start:stop].to(device), mask_cpu[start:stop].to(device))

        def embed_codes(ids, mask):
            return self.embed(self._embed_u(ids, mask), mask)[0]

        def collect_qk(block):
            values = [[], []]
            for ids, mask in batches():
                raw = block.attn.project(block.attn_norm(embed_codes(ids, mask)), mask)
                for target, tensor in zip(values, raw[:2], strict=True):
                    target.append(_valid_values(tensor, mask))
            return [torch.cat(group, dim=-1) for group in values]

        def collect_deep(block):
            values = []
            for ids, mask in batches():
                out, _, _ = block(embed_codes(ids, mask), mask)
                values.append(_valid_values(self.deep_projection(out), mask))
            return torch.cat(values, dim=-1)

        embed_values = torch.cat([_valid_values(self._embed_u(ids, mask), mask) for ids, mask in batches()], dim=-1)
        embed_report = self.embed.fit_values(embed_values)
        del embed_values
        exact_ref = (self.qk_mode, self.mapping) == ('binary', 'pow2_l1')
        qk_values = collect_qk(self.block)
        attn_report = (self.block.attn.fit_calibration(*qk_values) if self.qk_mode != 'continuous'
                       else {'q': None, 'k': None})
        if exact_ref:
            ref_values = None
        else:
            # Re-instantiation must not consume the run's RNG; copy every shared
            # tensor by name, then fit binary Q/K on the same preactivations.
            with torch.random.fork_rng(devices=[]):
                reference = _PABlock(self.width, self.heads, self.steps, self.ff_width, 'binary', 'pow2_l1')
            reference = reference.to(device)
            reference.load_state_dict(self.block.state_dict(), strict=False)
            reference.attn.fit_calibration(*qk_values)
            ref_values = collect_deep(reference)
        del qk_values
        deep_report = self.deep.fit_values(collect_deep(self.block), reference=ref_values)
        return {'embed': embed_report, 'attention': attn_report, 'deep': deep_report}

    def optimizer_groups(self) -> list[dict]:
        decay = {id(m.weight) for m in self.modules() if isinstance(m, (nn.Linear, nn.Embedding))}
        with_decay, without_decay = [], []
        for param in self.parameters():
            (with_decay if id(param) in decay else without_decay).append(param)
        return [{'params': with_decay, 'weight_decay': 0.01}, {'params': without_decay, 'weight_decay': 0.0}]
