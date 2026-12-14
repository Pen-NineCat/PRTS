"""In-memory D1 replay of a frozen, signed PAClassifier (no I/O or data access).

The classifier's batch and internal padded width stay fixed. Interventions use
query chunks, retaining full key rows for normalization and V aggregation.
Only O(B*L) traces leave replay_batch; dense native/gauge workspaces exist
transiently within the call. Callers own FP32/CUDA deterministic settings, row
identity, and persistence of any aggregated diagnostics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.nn import functional as F

from .attention import _check_dense_precision, _check_score_range, weight_rows
from .model import PAClassifier

D1A_VARIANTS = (
    "mass_p_shape_p", "mass_x_shape_p", "mass_p_shape_x", "mass_x_shape_x",
    "abs_p", "exact_l1", "zero_toggle",
)
D1B_VARIANTS = ("original", "fold_q", "fold_k", "fold_both", *(f"permute_k_{i}" for i in range(4)))
PERMUTATION_SEEDS = (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344)
PERMUTATION_SCHEME = "active-token-hash32-stable-token-tiebreak-v1"


@dataclass(frozen=True, slots=True)
class RowTrace:
    """All fields are [T,B,H,L]; invalid queries contribute zero.

    Scores are the signed dot products before mapping. Extrema ignore illegal
    keys (empty extrema are zero). Score changes compare against native scores
    on the same legal pairs, distinguishing the three signs -/0/+.
    """

    key_count: Tensor
    score_abs_sum: Tensor
    score_sum: Tensor
    score_min: Tensor
    score_max: Tensor
    score_pos: Tensor
    score_neg: Tensor
    score_zero: Tensor
    score_changed: Tensor
    score_sign_changed: Tensor
    zero_score: Tensor
    l1: Tensor
    cancellation: Tensor


@dataclass(frozen=True, slots=True)
class ReplayVariant:
    """Detached, device-local classifier outputs and O(B*L) diagnostics.

    Context is [T,B,H,L,D]; mixed (projected attention), residual (first add),
    deep_u and deep_codes are [T,B,L,W]. Pooled is the actual [B,T*W] head
    input. Permutation counts measure changed and eligible nonzero K entries,
    not the number of token positions or the number of permuted groups.
    """

    logits: Tensor
    pooled: Tensor
    deep_u: Tensor
    deep_codes: Tensor
    mixed: Tensor
    residual: Tensor
    context: Tensor
    rows: RowTrace
    changed_k: int = 0
    active_k: int = 0


@dataclass(frozen=True, slots=True)
class ReplayBatch:
    original: ReplayVariant
    d1a: dict[str, ReplayVariant]
    d1b: dict[str, ReplayVariant]
    checks: dict[str, bool | float]
    valid_mask: Tensor
    embed_codes: Tensor
    deep_threshold: Tensor


def _hash32(x: Tensor) -> Tensor:
    # Two rounds of xor-shift and multiplication, reduced modulo 2**32.
    # Every intermediate fits int64 on both CPU and CUDA.
    for _ in range(2):
        x = ((x ^ (x >> 16)) * 0x045D9F3B) & 0xFFFFFFFF
    return x ^ (x >> 16)


def _permute_k(k: Tensor, row_ids: Tensor, seed: int, replicate_seed: int) -> Tensor:
    """Reassign K sign codes only within each (physical row,T,H,D) support."""
    steps, _, heads, length, channels = k.shape
    groups = torch.arange(steps * heads * channels, dtype=torch.int64, device=k.device)
    groups = groups.reshape(steps, 1, heads, channels, 1)
    sample = _hash32(row_ids.reshape(1, -1, 1, 1, 1) ^ seed)
    group = _hash32(groups ^ replicate_seed)
    tokens = torch.arange(length, dtype=torch.int64, device=k.device)
    # Independently ordered by physical row, slot, head, channel, and draw.
    base = _hash32(sample ^ group)
    priorities = _hash32((base + tokens * 0x9E3779B9) & 0xFFFFFFFF)
    values = k.transpose(-2, -1)
    active = values != 0
    order = (priorities + (~active) * (1 << 32)).argsort(dim=-1, stable=True)
    active_rank = (active.cumsum(dim=-1) - 1).clamp_min_(0)
    signs = values.gather(-1, order.gather(-1, active_rank)).masked_fill_(~active, 0)
    return signs.transpose(-2, -1).contiguous()


def _pow2_l1(scores: Tensor) -> Tensor:
    mass = scores.to(torch.int64).abs().sum(dim=-1, keepdim=True)
    _, exponent = torch.frexp((mass.clamp_min_(1) - 1).double())
    return scores / torch.exp2(exponent.to(scores.dtype))


def _max_gap2(scores: Tensor, legal: Tensor) -> Tensor:
    maximum = scores.masked_fill(~legal, -torch.inf).amax(dim=-1, keepdim=True)
    maximum = torch.where(legal.any(dim=-1, keepdim=True), maximum, 0)
    return torch.exp2((scores - maximum - 1).masked_fill(~legal, -torch.inf))


def _native_weights(scores: Tensor, legal: Tensor, mapping: str, width: int) -> Tensor:
    # Same operation order as frozen weight_rows, after masking scores. Batch
    # validation and the dense frozen oracle allow chunks to skip host syncs.
    if mapping == "pow2_l1":
        return _pow2_l1(scores)
    if mapping == "max_gap2":
        return _max_gap2(scores, legal)
    logits = (scores / math.sqrt(width)).masked_fill(~legal, -torch.inf)
    logits = torch.where(legal.any(dim=-1, keepdim=True), logits, 0)
    return torch.softmax(logits, dim=-1).masked_fill(~legal, 0)


def _d1a_weights(scores: Tensor, legal: Tensor, native: Tensor, mapping: str):
    """Yield each weight chunk; scores at illegal indices must already be zero."""
    p = native if mapping == "pow2_l1" else _pow2_l1(scores)
    x = native if mapping == "max_gap2" else _max_gap2(scores, legal)
    mp, mx = (w.abs().sum(dim=-1, keepdim=True) for w in (p, x))
    absolute = scores.abs().sum(dim=-1, keepdim=True)
    nonzero = absolute != 0
    # These guards avoid normalizing zero mass; the source's zero handling is
    # reinstated below, including native softmax's uniform legal zero rows.
    exact = scores / torch.where(nonzero, absolute, 1)
    yield "mass_p_shape_p", torch.where(nonzero, p, native)
    yield "mass_x_shape_p", torch.where(nonzero, mx * (p / torch.where(nonzero, mp, 1)), native)
    yield "mass_p_shape_x", torch.where(nonzero, mp * (x / torch.where(nonzero, mx, 1)), native)
    yield "mass_x_shape_x", torch.where(nonzero, x, native)
    yield "abs_p", torch.where(nonzero, p.abs(), native)
    yield "exact_l1", torch.where(nonzero, exact, native)
    if mapping != "softmax":
        yield "zero_toggle", torch.where(nonzero, native, x if mapping == "pow2_l1" else p)


def _score_trace(scores: Tensor, legal: Tensor, native_scores: Tensor) -> dict[str, Tensor]:
    keys = legal.sum(dim=-1).expand_as(scores[..., 0])
    absolute = scores.abs().sum(dim=-1)
    return {
        "key_count": keys,
        "score_abs_sum": absolute,
        "score_sum": scores.sum(dim=-1),
        "score_min": scores.masked_fill(~legal, torch.inf).amin(dim=-1).masked_fill(keys == 0, 0),
        "score_max": scores.masked_fill(~legal, -torch.inf).amax(dim=-1).masked_fill(keys == 0, 0),
        "score_pos": (scores > 0).sum(dim=-1),
        "score_neg": (scores < 0).sum(dim=-1),
        "score_zero": ((scores == 0) & legal).sum(dim=-1),
        "score_changed": (scores != native_scores).sum(dim=-1),
        "score_sign_changed": (scores.sign() != native_scores.sign()).sum(dim=-1),
        "zero_score": (absolute == 0) & (keys > 0),
    }


def _weight_trace(weights: Tensor) -> tuple[Tensor, Tensor]:
    mass = weights.abs().sum(dim=-1)
    return mass, (mass - weights.sum(dim=-1).abs()).clamp_min_(0)


def _context(weights: Tensor, v: Tensor, legal: Tensor) -> Tensor:
    return (weights @ v).masked_fill(~legal.any(dim=-1, keepdim=True), 0)


def _suffix(model: PAClassifier, embed: Tensor, mask: Tensor, context: Tensor, visible: Tensor) -> dict[str, Tensor]:
    """Frozen attention output, first residual, FFN, second residual, readout."""
    length = visible.shape[1]
    invalid = ~mask[None, :, :, None]
    block = model.block
    mixed = block.attn.out(context.transpose(2, 3).flatten(3)).masked_fill(invalid, 0)
    residual = embed + mixed
    x = residual + block.fc2(F.gelu(block.fc1(block.ff_norm(residual))))
    deep_u = model.deep_projection(x.masked_fill(invalid, 0))
    codes = model.deep(deep_u, mask)[0][:, :, :length]
    pooled = (codes.sum(dim=2) / visible.sum(dim=1)[None, :, None]).transpose(0, 1).flatten(1)
    return {
        "logits": model.head(pooled), "pooled": pooled, "deep_codes": codes,
        "deep_u": deep_u[:, :, :length], "mixed": mixed[:, :, :length],
        "residual": residual[:, :, :length], "context": context[..., :length, :],
    }


def _same(x: Tensor, y: Tensor) -> Tensor:
    return (x == y).all()


def _compare(checks: dict[str, Tensor], name: str, expected: dict[str, Tensor], actual: dict[str, Tensor],
             atol: float, rtol: float) -> None:
    checks[f"{name}_deep_codes"] = _same(expected["deep_codes"], actual["deep_codes"])
    checks[f"{name}_predictions"] = _same(expected["logits"].argmax(-1), actual["logits"].argmax(-1))
    continuous = []
    for key, ref in expected.items():
        if key != "deep_codes":
            got = actual[key]
            checks[f"{name}_{key}_max_abs"] = (got - ref).abs().amax()
            continuous.append(torch.isclose(got, ref, atol=atol, rtol=rtol).all())
    checks[f"{name}_continuous"] = torch.stack(continuous).all()


def _export_checks(checks: dict[str, Tensor]) -> dict[str, bool | float]:
    values = torch.stack([value.to(torch.float32) for value in checks.values()]).cpu().tolist()
    result = {key: bool(x) if value.dtype == torch.bool else x
              for (key, value), x in zip(checks.items(), values, strict=True)}
    failed = [key for key, value in result.items() if value is False]
    if failed:
        raise RuntimeError("D1 replay invariant failed: " + ", ".join(failed))
    return result


@torch.no_grad()
def replay_batch(
    model: PAClassifier,
    ids: Tensor,
    mask: Tensor,
    *,
    row_ids: Tensor,
    seed: int,
    query_chunk_size: int = 64,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> ReplayBatch:
    """Replay D1-A and D1-B for one fixed batch of a signed FP32 eval model.

    ``mask`` and ``ids`` retain their original shape. ``row_ids`` must contain
    unique physical sample indices (CPU or batch device), independent of batch
    boundaries and row order. The source ``seed`` and row IDs are unsigned
    32-bit integers, and the four replicates do not consume PyTorch RNG state.
    Invariant failures raise before any result is returned. Softmax retains
    its native zero-score mapping in each D1-A cell and has no zero toggle.
    """
    if (model.training or model.qk_mode != "signed" or model.mapping not in ("pow2_l1", "max_gap2", "softmax")
            or model.block.attn.qk_mode != "signed" or model.block.attn.mapping != model.mapping
            or any(p.dtype != torch.float32 for p in model.parameters())):
        raise ValueError("D1 replay requires a signed FP32 PAClassifier in eval mode")
    if type(query_chunk_size) is not int or query_chunk_size < 1:
        raise ValueError("query_chunk_size must be a positive integer")
    if not all(math.isfinite(tol) and tol >= 0 for tol in (atol, rtol)):
        raise ValueError("replay tolerances must be nonnegative and finite")
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("seed must be an unsigned 32-bit integer")
    model._check_ids(ids, mask, device=model.token_embedding.weight.device)
    _check_dense_precision(model.token_embedding.weight)
    if (not isinstance(row_ids, Tensor) or row_ids.shape != (ids.shape[0],)
            or row_ids.dtype not in (torch.int32, torch.int64)
            or (row_ids.device.type != "cpu" and row_ids.device != ids.device)):
        raise ValueError("row_ids must be integer [B] physical indices on CPU or the batch device")
    if (not ((row_ids >= 0) & (row_ids.to(torch.int64) <= 0xFFFFFFFF)).all().item()
            or row_ids.unique().numel() != row_ids.numel()):
        raise ValueError("row_ids must be unique unsigned 32-bit physical indices")
    row_ids = row_ids.to(device=ids.device, dtype=torch.int64)

    padded_ids, padded_mask = model._pad_to_width(ids, mask)
    embed_u = model._embed_u(padded_ids, padded_mask)
    embed = model.embed(embed_u, padded_mask)[0]
    attn = model.block.attn
    width, length, mapping = attn.head_width, padded_ids.shape[1], model.mapping
    # D1-A uses both domains regardless of the source mapping.
    for domain in ("pow2_l1", "max_gap2"):
        _check_score_range(domain, width, length, torch.float32)
    u_q, u_k, v = attn.project(model.block.attn_norm(embed), padded_mask)
    q = attn.q_quantizer(u_q, padded_mask)[0]
    k = attn.k_quantizer(u_k, padded_mask)[0]
    invalid = ~padded_mask[None, :, None, :, None]
    q, k, v = (value.masked_fill(invalid, 0) for value in (q, k, v))
    deep_threshold = model.deep.theta.reshape(-1, 1, 1, 1)
    finite = [torch.isfinite(value).all() for value in (embed_u, model.embed.theta, attn.q_quantizer.theta,
                                                        attn.k_quantizer.theta, deep_threshold)]

    reference_legal = (padded_mask[:, :, None] & padded_mask[:, None, :])[None, :, None]
    reference_scores = (q @ k.transpose(-2, -1)).masked_fill_(~reference_legal, 0)
    expected = _suffix(model, embed, padded_mask,
                       _context(weight_rows(reference_scores, reference_legal, mapping, width), v, reference_legal), mask)
    # Preserve the frozen BMM dimensions for identity gates: changing the
    # query dimension can change CUDA summation/tiling even in full FP32.
    native_context = _context(_native_weights(reference_scores, reference_legal, mapping, width), v, reference_legal)
    checks: dict[str, Tensor] = {}
    slices = tuple(slice(start, min(start + query_chunk_size, length))
                   for start in range(0, length, query_chunk_size))

    def chunks(q_branch: Tensor, k_branch: Tensor):
        kt = k_branch.transpose(-2, -1)
        for query in slices:
            legal = padded_mask[None, :, None, query, None] & padded_mask[None, :, None, None, :]
            score = (q_branch[..., query, :] @ kt).masked_fill_(~legal, 0)
            yield query, legal, score

    def build(context_parts: list[Tensor], weight_parts: list[tuple[Tensor, Tensor]], score_fields: dict[str, Tensor],
              **kwargs) -> ReplayVariant:
        context = torch.cat(context_parts, dim=-2)
        # Check even the padded internal context; expose only input width.
        finite.append(torch.isfinite(context).all())
        suffix = _suffix(model, embed, padded_mask, context, mask)
        finite.extend(torch.isfinite(val).all() for name, val in suffix.items() if name != "context")
        l1, cancellation = (torch.cat(parts, dim=-1)[..., :mask.shape[1]]
                            for parts in zip(*weight_parts, strict=True))
        finite.extend((torch.isfinite(l1).all(), torch.isfinite(cancellation).all()))
        return ReplayVariant(**suffix, rows=RowTrace(**score_fields, l1=l1, cancellation=cancellation), **kwargs)

    def combine(parts: list[dict[str, Tensor]]) -> dict[str, Tensor]:
        return {key: torch.cat([part[key] for part in parts], dim=-1)[..., :mask.shape[1]] for key in parts[0]}

    a_names = D1A_VARIANTS[:-1] if mapping == "softmax" else D1A_VARIANTS
    native_cell = {"pow2_l1": "mass_p_shape_p", "max_gap2": "mass_x_shape_x"}.get(mapping)
    names = tuple(name for name in a_names if name != native_cell)
    contexts = {name: [] for name in names}
    moments = {name: [] for name in names}
    scores, mask_matches, score_matches, native_moments = [], [], [], []
    for query, legal, score in chunks(q, k):
        mask_matches.append(_same(legal, reference_legal[..., query, :]))
        native_score = reference_scores[..., query, :]
        score_matches.append(_same(score, native_score))
        scores.append(_score_trace(score, legal, native_score))
        weights = _native_weights(score, legal, mapping, width)
        native_moments.append(_weight_trace(weights))
        for name, alternative in _d1a_weights(score, legal, weights, mapping):
            if name != native_cell:
                affected = scores[-1]["zero_score"] if name == "zero_toggle" else ~scores[-1]["zero_score"]
                contexts[name].append(torch.where(affected[..., None], _context(alternative, v, legal),
                                                   native_context[..., query, :]))
                moments[name].append(_weight_trace(alternative))
    checks["native_mask"] = torch.stack(mask_matches).all()
    checks["native_scores"] = torch.stack(score_matches).all()
    native_score_trace = combine(scores)
    original = build([native_context], native_moments, native_score_trace)
    replayed = {key: getattr(original, key) for key in expected}
    _compare(checks, "native", expected, replayed, atol, rtol)
    d1a = {name: original if name == native_cell else
           build(contexts.pop(name), moments.pop(name), native_score_trace) for name in a_names}

    # Common gauge: flip a fixed channel pattern in both Q and K, identically
    # across tokens and samples. Mixed zeros (including signed zero) stay zero.
    gauge_index = torch.arange(q.shape[0] * q.shape[2] * width, device=q.device)
    gauge_sign = ((gauge_index % 2) * 2 - 1).reshape(q.shape[0], 1, q.shape[2], 1, width)
    gauge_legal = padded_mask[None, :, None, :, None] & padded_mask[None, :, None, None, :]
    gauge_score = ((q * gauge_sign) @ (k * gauge_sign).transpose(-2, -1)).masked_fill_(~gauge_legal, 0)
    checks["gauge_mask"] = _same(gauge_legal, reference_legal)
    checks["gauge_scores"] = _same(gauge_score, reference_scores)
    gauge_context = _context(_native_weights(gauge_score, gauge_legal, mapping, width), v, gauge_legal)
    del gauge_score
    gauge = _suffix(model, embed, padded_mask, gauge_context, mask)
    _compare(checks, "gauge", replayed, gauge, atol, rtol)
    del gauge, gauge_context

    # Independent frozen end-to-end hard feature/readout check, using changed
    # pad IDs that would fail embedding lookup if the native PAD path leaked.
    pad_ids = ids.masked_fill(~mask, torch.iinfo(ids.dtype).max)
    pad_codes = model.token_features(pad_ids, mask)
    pad_pooled = (pad_codes.sum(dim=2) / mask.sum(dim=1)[None, :, None]).transpose(0, 1).flatten(1)
    pad_logits = model.head(pad_pooled)
    checks["pad_invariant"] = (_same(pad_codes, expected["deep_codes"])
                               & _same(pad_logits.argmax(-1), expected["logits"].argmax(-1))
                               & torch.isclose(pad_logits, expected["logits"], atol=atol, rtol=rtol).all())

    d1b = {"original": original}
    q_abs, k_abs = q.abs(), k.abs()
    q_support, k_support = q != 0, k != 0
    support, tails, changes = [], [], []
    active_k = k_support.sum(dtype=torch.int64)
    k_positive, k_negative = (k > 0).sum(dim=-2), (k < 0).sum(dim=-2)
    for i, name in enumerate(D1B_VARIANTS[1:]):
        permuted = i >= 3
        if permuted:
            qb, kb = q, _permute_k(k, row_ids, seed, PERMUTATION_SEEDS[i - 3])
            tails.append(_same((kb > 0).sum(dim=-2), k_positive) & _same((kb < 0).sum(dim=-2), k_negative))
            changes.append((kb != k).sum(dtype=torch.int64))
        else:
            qb, kb = ((q_abs, k), (q, k_abs), (q_abs, k_abs))[i]
        support.append(_same(qb != 0, q_support) & _same(kb != 0, k_support))
        contexts_branch, moments_branch, scores_branch = [], [], []
        for query, legal, score in chunks(qb, kb):
            row_trace = _score_trace(score, legal, reference_scores[..., query, :])
            scores_branch.append(row_trace)
            weights = _native_weights(score, legal, mapping, width)
            contexts_branch.append(torch.where(row_trace["score_changed"][..., None] > 0,
                                               _context(weights, v, legal), native_context[..., query, :]))
            moments_branch.append(_weight_trace(weights))
        d1b[name] = build(contexts_branch, moments_branch, combine(scores_branch))
    checks["support"] = torch.stack(support).all()
    checks["permutation_tails"] = torch.stack(tails).all()
    checks["finite"] = torch.stack(finite).all()
    checks_out = _export_checks(checks)
    eligible, *permuted_counts = torch.stack([active_k, *changes]).cpu().tolist()
    for name, changed in zip(D1B_VARIANTS[-4:], permuted_counts, strict=True):
        d1b[name] = replace(d1b[name], changed_k=changed, active_k=eligible)
    return ReplayBatch(original, d1a, d1b, checks_out, mask, embed[:, :, :mask.shape[1]], deep_threshold)
