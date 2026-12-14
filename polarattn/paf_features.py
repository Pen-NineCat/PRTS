"""PA-F: paired context-only features from one frozen signed PA2 prefix.

One call consumes one batch and performs no data, checkpoint, or cache I/O.
The caller owns the source/split, row order, 64-row CUDA batches (unaltered
short final batch), and deterministic runtime configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from .attention import PolarAttention, _check_dense_precision, weight_rows
from .model import PAClassifier

_BATCH_SIZE = 64
# (encoding slots, width, heads, padded sequence length) of the PA2 FormalJob.
_FORMAL_SHAPE = (4, 128, 4, 64)


@dataclass(frozen=True, slots=True)
class PAFCounts:
    """Batch audit counts. Legal counts exclude slot/head multiplicity.

    Q/K counts are int64 [slot, head] on the input device and apply to both
    arms. The native context error is None on batches not checked against the
    frozen attention trace.
    """

    rows: int
    legal_queries: int
    legal_pairs: int
    q_events: Tensor
    k_events: Tensor
    native_context_max_abs: float | None


class PAFPair(NamedTuple):
    signed: Tensor
    folded: Tensor
    counts: PAFCounts


def _check_invariants(checks: dict[str, Tensor]) -> None:
    flags = torch.stack(tuple(checks.values())).tolist()
    failed = [name for name, passed in zip(checks, flags, strict=True) if not passed]
    if failed:
        raise RuntimeError('PA-F invariant failed: ' + ', '.join(failed))


def _context(
    q: Tensor, k: Tensor, v: Tensor, legal: Tensor, has_keys: Tensor, head_width: int
) -> tuple[Tensor, Tensor, Tensor]:
    # Preserve the native BMM dimensions and output layout, including PAD.
    scores = (q @ k.transpose(-2, -1)).masked_fill(~legal, 0)
    weights = weight_rows(scores, legal, 'pow2_l1', head_width)
    context = (weights @ v).masked_fill(~has_keys, 0)
    return context, scores, weights


def _pool(context: Tensor, legal_queries: Tensor) -> Tensor:
    # [T,B,H,L,D] -> [T,B,H,D] -> [B,T,H,D] -> [B,T*H*D].
    return (context.sum(dim=-2) / legal_queries[None, :, None, None]).transpose(0, 1).flatten(1)


def _check_native(
    attn: PolarAttention, q: Tensor, k: Tensor, v: Tensor, mask: Tensor, legal: Tensor,
    scores: Tensor, weights: Tensor, context: Tensor, total_queries: Tensor, total_pairs: Tensor,
) -> float:
    # The frozen mix exposes the native attention trace before W_o; neither
    # this oracle nor the normal extraction path needs any of the old suffix.
    native_context, trace = attn.mix(q, k, v, mask, causal=False, diagnostics=True)
    if (trace is None or native_context.shape != context.shape or trace['legal'].shape != legal.shape
            or trace['scores'].shape != scores.shape or trace['weights'].shape != weights.shape
            or trace['valid_rows'].shape != (attn.steps, attn.heads)
            or trace['legal_pairs'].shape != (attn.steps, attn.heads)):
        raise RuntimeError('PA-F invariant failed: native trace shape')
    _check_invariants({
        'native legal mask': (trace['legal'] == legal).all(),
        'native legal counts': ((trace['valid_rows'] == total_queries).all()
                                & (trace['legal_pairs'] == total_pairs).all()),
        'native scores': (trace['scores'] == scores).all(),
        'native weights': (trace['weights'] == weights).all(),
        'native context parity': torch.isclose(native_context, context, atol=1e-6, rtol=1e-5).all(),
    })
    return (native_context - context).abs().amax().item()


@torch.inference_mode()
def _extract_pair(model: PAClassifier, ids: Tensor, mask: Tensor, check_native: bool) -> PAFPair:
    block = model.block
    attn = block.attn
    q_quantizer, k_quantizer = attn.q_quantizer, attn.k_quantizer
    if (model.training or (model.qk_mode, model.mapping) != ('signed', 'pow2_l1')
            or (attn.qk_mode, attn.mapping) != ('signed', 'pow2_l1') or model.embed.mode != 'binary'
            or q_quantizer is None or k_quantizer is None or q_quantizer.mode != 'signed'
            or k_quantizer.mode != 'signed' or any(p.dtype != torch.float32 for p in model.parameters())):
        raise ValueError('PA-F requires a signed pow2_l1 FP32 PAClassifier in eval mode')
    if type(check_native) is not bool:
        raise ValueError('check_native must be boolean')
    weight = model.token_embedding.weight
    _check_dense_precision(weight)
    model._check_ids(ids, mask, device=weight.device)
    if ids.shape[0] > _BATCH_SIZE:
        raise ValueError('PA-F accepts at most 64 rows per batch')
    if weight.device.type == 'cuda':
        if (model.steps, model.width, model.heads, model.max_len) != _FORMAL_SHAPE:
            raise ValueError('CUDA PA-F requires the formal PA2 dimensions (4 slots, 128 width, 4 heads, max_len 64)')
        if (not torch.are_deterministic_algorithms_enabled()
                or torch.is_deterministic_algorithms_warn_only_enabled()):
            raise ValueError('CUDA PA-F requires strict deterministic algorithms')
    elif weight.device.type != 'cpu':
        raise ValueError('PA-F supports formal CUDA and synthetic CPU extraction only')

    visible_lengths = mask.sum(dim=-1)
    ids, mask = model._pad_to_width(ids, mask)
    embed = model.embed(model._embed_u(ids, mask), mask)[0]
    u_q, u_k, v = attn.project(block.attn_norm(embed), mask)
    q = q_quantizer(u_q, mask)[0]
    k = k_quantizer(u_k, mask)[0]
    invalid = ~mask[None, :, None, :, None]
    q_pad_ok = (q.ne(0) & invalid).logical_not().all()
    k_pad_ok = (k.ne(0) & invalid).logical_not().all()
    v_pad_ok = (v.ne(0) & invalid).logical_not().all()
    # Same masking and layouts as native mix, even though PAD was already zero.
    q, k, v = (x.masked_fill(invalid, 0) for x in (q, k, v))
    q_folded, k_folded = q.abs(), k.abs()
    q_active, k_active = q.ne(0), k.ne(0)
    q_events = q_active.sum(dim=(1, 3, 4), dtype=torch.int64)
    k_events = k_active.sum(dim=(1, 3, 4), dtype=torch.int64)

    legal = mask[:, :, None] & mask[:, None, :]
    legal_broadcast = legal[None, :, None]
    legal_query_mask = legal.any(dim=-1)
    has_keys = legal_query_mask[None, :, None, :, None]
    legal_queries = legal_query_mask.sum(dim=-1)
    legal_pairs = legal.sum(dim=(-2, -1))
    total_queries, total_pairs = legal_queries.sum(), legal_pairs.sum()

    signed_context, signed_scores, signed_weights = _context(q, k, v, legal_broadcast, has_keys, attn.head_width)
    native_error = (_check_native(attn, q, k, v, mask, legal, signed_scores, signed_weights,
                                  signed_context, total_queries, total_pairs) if check_native else None)
    del signed_scores, signed_weights
    folded_context, folded_scores, folded_weights = _context(
        q_folded, k_folded, v, legal_broadcast, has_keys, attn.head_width)
    del folded_weights
    signed = _pool(signed_context, legal_queries)
    folded = _pool(folded_context, legal_queries)

    _check_invariants({
        'legal query and pair counts': ((legal_queries == visible_lengths).all()
                                        & (legal_pairs == visible_lengths.square()).all()),
        'Q/K support parity': ((q_active == q_folded.ne(0)).all() & (k_active == k_folded.ne(0)).all()),
        'nonnegative folded scores': folded_scores.ge(0).all(),
        'PAD stays zero': (q_pad_ok & k_pad_ok & v_pad_ok
                           & (~mask[None, :, :, None] & embed.ne(0)).logical_not().all()
                           & (~has_keys & (signed_context.ne(0) | folded_context.ne(0))).logical_not().all()),
        'finite context and features': (torch.isfinite(signed_context).all() & torch.isfinite(folded_context).all()
                                        & torch.isfinite(signed).all() & torch.isfinite(folded).all()),
    })
    queries, pairs = torch.stack((total_queries, total_pairs)).tolist()
    counts = PAFCounts(ids.shape[0], queries, pairs, q_events, k_events, native_error)
    return PAFPair(signed, folded, counts)


def extract_pair(model: PAClassifier, ids: Tensor, mask: Tensor, *, check_native: bool = False) -> PAFPair:
    """Return signed and dual-folded FP32 [B, T*width] pre-W_o context means.

    The formal shape is [B, 512]. Pool only legal queries and flatten in
    slot/head/channel order. Features are detached, ordinary tensors that can
    be used by a trainable readout. Use ``check_native=True`` on one batch per
    source/split for the same-shape native attention parity gate; the other
    invariants are checked on every call. The eval model is not mutated.
    """
    signed, folded, counts = _extract_pair(model, ids, mask, check_native)
    # Inference tensors cannot be saved for the new readout's backward pass.
    with torch.inference_mode(False), torch.no_grad():
        return PAFPair(signed.clone(), folded.clone(), PAFCounts(
            counts.rows, counts.legal_queries, counts.legal_pairs, counts.q_events.clone(),
            counts.k_events.clone(), counts.native_context_max_abs,
        ))
