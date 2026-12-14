"""D4: Structured Binding Stress Tests for PolarAttn v2 (and v1 comparison).

Two complementary 1-hop binding benchmarks designed so bag-of-words / zero-attention
baselines are mathematically locked at 50.0% chance:

1. ``d4_swap`` (Exact PA2-plan D4 specification):
   Same-BoW speaker-sentiment swap with a fixed target speaker group and shuffled
   clause positions plus random filler tokens. Every twin pair ``(x_+, x_-)`` has
   the literally identical token multiset and identical length; only which speaker
   is adjacent to which sentiment word is swapped.

2. ``d4_content`` (1-hop pure content key-value routing):
   Exact balanced 4-tuples ``(Q_a, a_+, b_-, rest)``, ``(Q_b, a_+, b_-, rest)``,
   ``(Q_a, a_-, b_+, rest)``, ``(Q_b, a_-, b_+, rest)`` with ``N=48`` entities,
   ``K=8`` balanced clauses (4 POS + 4 NEG), and random neutral fillers, all
   tokens randomly permuted so positional shortcuts are impossible. Train and
   validation splits partition entity pairs ``{a, b}`` disjointly.

Both benchmarks include explicit ``zero_attn`` (mixed=0) and ``uniform_attn``
(weights=1/L) control arms on the exact same backbone to certify empirically
that Q/K selectivity is required.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time

import torch
from polarenc import runner
from torch import Tensor, nn
from torch.nn import functional as F

from .attention_v2 import PolarAttentionV2
from .model import PAClassifier
from .model_v2 import PAClassifierV2

VERSION = "pa-d4-binding-v1"
REGULARIZER = 0.50
CLIP_NORM = 1.0
LR = 1e-3
BATCH_SIZE = 64
CALIB_ROWS = 2048


@dataclass(frozen=True)
class BindingDataset:
    name: str
    vocab_size: int
    max_len: int
    train_tokens: Tensor
    train_mask: Tensor
    train_labels: Tensor
    val_tokens: Tensor
    val_mask: Tensor
    val_labels: Tensor
    meta: dict


def _pad_sequences(seqs: list[list[int]], max_len: int) -> tuple[Tensor, Tensor]:
    n = len(seqs)
    tokens = torch.zeros((n, max_len), dtype=torch.int64)
    mask = torch.zeros((n, max_len), dtype=torch.bool)
    for i, seq in enumerate(seqs):
        L = len(seq)
        if L == 0 or L > max_len:
            raise ValueError(f"invalid sequence length {L} for max_len={max_len}")
        tokens[i, :L] = torch.tensor(seq, dtype=torch.int64)
        mask[i, :L] = True
    return tokens, mask


def build_d4_swap(
    *,
    n_train_twins: int = 4096,
    n_val_twins: int = 1024,
    n_target_speakers: int = 4,
    n_distractor_speakers: int = 16,
    n_pos_words: int = 16,
    n_neg_words: int = 16,
    n_fillers: int = 32,
    clauses_per_seq: int = 4,
    min_fillers: int = 4,
    max_fillers: int = 16,
    max_len: int = 32,
    seed: int = 4041,
) -> BindingDataset:
    """Build exact-BoW contrastive twin dataset (same token multiset per twin).

    Each sequence places ``clauses_per_seq`` contiguous ``[speaker, sentiment]``
    pairs into fixed 2-token clause slots ``(0,1), (2,3), ..., (2K-2, 2K-1)``
    in random slot order, followed by ``[min_fillers, max_fillers]`` random
    neutral filler tokens. Every twin pair ``(x_+, x_-)`` has the literally
    identical token multiset and identical sequence length.
    """
    if clauses_per_seq < 2 or clauses_per_seq % 2 != 0:
        raise ValueError("clauses_per_seq must be an even integer >= 2")
    rng = random.Random(seed)

    t_start = 1
    d_start = t_start + n_target_speakers
    p_start = d_start + n_distractor_speakers
    n_start = p_start + n_pos_words
    f_start = n_start + n_neg_words
    vocab_size = f_start + n_fillers

    targets = list(range(t_start, d_start))
    distractors = list(range(d_start, p_start))
    pos_words = list(range(p_start, n_start))
    neg_words = list(range(n_start, f_start))
    fillers = list(range(f_start, vocab_size))

    # Partition (pos_word, neg_word) pairs disjointly between train (75%) and val (25%)
    # while every individual word appears equally in both splits!
    all_pn_pairs = [(pw, nw) for pw in pos_words for nw in neg_words]
    rng.shuffle(all_pn_pairs)
    split_cut = int(0.75 * len(all_pn_pairs))
    train_pn = all_pn_pairs[:split_cut]
    val_pn = all_pn_pairs[split_cut:]

    def sample_twins(n_twins: int, pn_pool: list[tuple[int, int]]) -> tuple[Tensor, Tensor, Tensor]:
        seqs: list[list[int]] = []
        labels: list[int] = []
        half = clauses_per_seq // 2
        for _ in range(n_twins):
            tgt = rng.choice(targets)
            dists = rng.sample(distractors, clauses_per_seq - 1)
            # Pick paired pos/neg words so overall sentiment count is exactly half POS, half NEG
            pw_main, nw_main = rng.choice(pn_pool)
            extra_pairs = [rng.choice(pn_pool) for _ in range(half - 1)]

            # Twin + (label=1): tgt gets pw_main, dists[0] gets nw_main
            clauses_pos = [(tgt, pw_main), (dists[0], nw_main)]
            # Twin - (label=0): tgt gets nw_main, dists[0] gets pw_main (exact BoW swap!)
            clauses_neg = [(tgt, nw_main), (dists[0], pw_main)]
            idx_d = 1
            for pw_e, nw_e in extra_pairs:
                clauses_pos.append((dists[idx_d], pw_e))
                clauses_neg.append((dists[idx_d], pw_e))
                clauses_pos.append((dists[idx_d + 1], nw_e))
                clauses_neg.append((dists[idx_d + 1], nw_e))
                idx_d += 2

            n_fill = rng.randint(min_fillers, max_fillers)
            fill_toks = [rng.choice(fillers) for _ in range(n_fill)]

            # Place clauses into fixed 2-token slots (0,1), (2,3), ... in random
            # slot order, followed by identical trailing fillers.
            def assemble(clauses: list[tuple[int, int]]) -> list[int]:
                order = list(clauses)
                rng.shuffle(order)
                out: list[int] = []
                for s, w in order:
                    out.append(s)
                    out.append(w)
                out.extend(fill_toks)
                return out

            seqs.append(assemble(clauses_pos))
            labels.append(1)
            seqs.append(assemble(clauses_neg))
            labels.append(0)

        toks, mask = _pad_sequences(seqs, max_len)
        return toks, mask, torch.tensor(labels, dtype=torch.int64)

    tr_tok, tr_mask, tr_y = sample_twins(n_train_twins, train_pn)
    va_tok, va_mask, va_y = sample_twins(n_val_twins, val_pn)
    return BindingDataset(
        name="d4_swap",
        vocab_size=vocab_size,
        max_len=max_len,
        train_tokens=tr_tok,
        train_mask=tr_mask,
        train_labels=tr_y,
        val_tokens=va_tok,
        val_mask=va_mask,
        val_labels=va_y,
        meta={
            "n_train": len(tr_y),
            "n_val": len(va_y),
            "n_target_speakers": n_target_speakers,
            "n_distractor_speakers": n_distractor_speakers,
            "clauses_per_seq": clauses_per_seq,
            "min_fillers": min_fillers,
            "max_fillers": max_fillers,
            "seed": seed,
        },
    )


def build_d4_content(
    *,
    n_train_quads: int = 3072,
    n_val_quads: int = 512,
    n_entities: int = 96,
    clauses_per_seq: int = 10,
    n_fillers: int = 32,
    min_fillers: int = 6,
    max_fillers: int = 18,
    max_len: int = 32,
    seed: int = 4042,
) -> BindingDataset:
    """Build exact balanced 4-tuple pure-content 1-hop key-value routing dataset.

    Each entity e in [0, n_entities) has three distinct tokens:
      - Q_e   (query asking for entity e's verdict)
      - e_POS (entity e has positive verdict)
      - e_NEG (entity e has negative verdict)

    Every 4-tuple picks two focal entities (a, b), (clauses_per_seq - 2) balanced
    distractor entity clauses, and random neutral fillers, producing:
      1. {Q_a, a_POS, b_NEG, rest, fillers} -> y = 1
      2. {Q_b, a_POS, b_NEG, rest, fillers} -> y = 0
      3. {Q_a, a_NEG, b_POS, rest, fillers} -> y = 0
      4. {Q_b, a_NEG, b_POS, rest, fillers} -> y = 1
    All tokens in each sequence are randomly permuted (zero positional cue).
    Focal pairs {a, b} are disjoint between train (75%) and val (25%).
    """
    if clauses_per_seq < 2 or clauses_per_seq % 2 != 0:
        raise ValueError("clauses_per_seq must be an even integer >= 2")
    if clauses_per_seq > n_entities:
        raise ValueError("clauses_per_seq must be <= n_entities")
    rng = random.Random(seed)

    def tok_q(e: int) -> int:
        return 1 + 3 * e

    def tok_pos(e: int) -> int:
        return 1 + 3 * e + 1

    def tok_neg(e: int) -> int:
        return 1 + 3 * e + 2

    f_start = 1 + 3 * n_entities
    vocab_size = f_start + n_fillers
    fillers = list(range(f_start, vocab_size))

    # Disjoint partition of unordered focal pairs {a, b}
    all_pairs = [(a, b) for a in range(n_entities) for b in range(a + 1, n_entities)]
    rng.shuffle(all_pairs)
    cut = int(0.75 * len(all_pairs))
    train_pairs = all_pairs[:cut]
    val_pairs = all_pairs[cut:]

    def sample_quads(n_quads: int, pair_pool: list[tuple[int, int]]) -> tuple[Tensor, Tensor, Tensor]:
        seqs: list[list[int]] = []
        labels: list[int] = []
        n_extra = clauses_per_seq - 2
        half_extra = n_extra // 2
        all_e = list(range(n_entities))
        for _ in range(n_quads):
            a, b = rng.choice(pair_pool)
            if rng.random() < 0.5:
                a, b = b, a
            others = [e for e in all_e if e != a and e != b]
            chosen = rng.sample(others, n_extra)
            rest_toks = [tok_pos(e) for e in chosen[:half_extra]] + [tok_neg(e) for e in chosen[half_extra:]]
            n_fill = rng.randint(min_fillers, max_fillers)
            fill_toks = [rng.choice(fillers) for _ in range(n_fill)]

            quad = (
                ([tok_q(a), tok_pos(a), tok_neg(b)] + rest_toks + fill_toks, 1),
                ([tok_q(b), tok_pos(a), tok_neg(b)] + rest_toks + fill_toks, 0),
                ([tok_q(a), tok_neg(a), tok_pos(b)] + rest_toks + fill_toks, 0),
                ([tok_q(b), tok_neg(a), tok_pos(b)] + rest_toks + fill_toks, 1),
            )
            for seq, y in quad:
                rng.shuffle(seq)
                seqs.append(seq)
                labels.append(y)

        toks, mask = _pad_sequences(seqs, max_len)
        return toks, mask, torch.tensor(labels, dtype=torch.int64)

    tr_tok, tr_mask, tr_y = sample_quads(n_train_quads, train_pairs)
    va_tok, va_mask, va_y = sample_quads(n_val_quads, val_pairs)
    return BindingDataset(
        name="d4_content",
        vocab_size=vocab_size,
        max_len=max_len,
        train_tokens=tr_tok,
        train_mask=tr_mask,
        train_labels=tr_y,
        val_tokens=va_tok,
        val_mask=va_mask,
        val_labels=va_y,
        meta={
            "n_train": len(tr_y),
            "n_val": len(va_y),
            "n_entities": n_entities,
            "clauses_per_seq": clauses_per_seq,
            "min_fillers": min_fillers,
            "max_fillers": max_fillers,
            "seed": seed,
        },
    )


def build_d4_signed(
    *,
    n_train_octs: int = 1536,
    n_val_octs: int = 256,
    n_entities: int = 64,
    clauses_per_seq: int = 10,
    n_fillers: int = 32,
    min_fillers: int = 6,
    max_fillers: int = 18,
    max_len: int = 32,
    seed: int = 4043,
) -> BindingDataset:
    """Build exact balanced 8-tuple signed entity-polarity routing dataset.

    Each entity e in [0, n_entities) has four tokens:
      - Q_e_PRO (asks if entity e is praised: e_POS->1, e_NEG->0)
      - Q_e_CON (asks if entity e is criticized: e_POS->0, e_NEG->1)
      - e_POS   (entity e praised)
      - e_NEG   (entity e criticized)

    Every 8-tuple pairs focal entities (a, b) with both polarity orientations and
    both query polarities, guaranteeing exact 50% marginal balance for every token
    and exact balanced POS/NEG counts within every sequence. All tokens are
    randomly permuted (zero positional cue), and focal pairs {a, b} are disjoint
    between train (75%) and val (25%).
    """
    if clauses_per_seq < 2 or clauses_per_seq % 2 != 0:
        raise ValueError("clauses_per_seq must be an even integer >= 2")
    if clauses_per_seq > n_entities:
        raise ValueError("clauses_per_seq must be <= n_entities")
    rng = random.Random(seed)

    def tok_q_pro(e: int) -> int:
        return 1 + 4 * e

    def tok_q_con(e: int) -> int:
        return 1 + 4 * e + 1

    def tok_pos(e: int) -> int:
        return 1 + 4 * e + 2

    def tok_neg(e: int) -> int:
        return 1 + 4 * e + 3

    f_start = 1 + 4 * n_entities
    vocab_size = f_start + n_fillers
    fillers = list(range(f_start, vocab_size))

    all_pairs = [(a, b) for a in range(n_entities) for b in range(a + 1, n_entities)]
    rng.shuffle(all_pairs)
    cut = int(0.75 * len(all_pairs))
    train_pairs = all_pairs[:cut]
    val_pairs = all_pairs[cut:]

    def sample_octs(n_octs: int, pair_pool: list[tuple[int, int]]) -> tuple[Tensor, Tensor, Tensor]:
        seqs: list[list[int]] = []
        labels: list[int] = []
        n_extra = clauses_per_seq - 2
        half_extra = n_extra // 2
        all_e = list(range(n_entities))
        for _ in range(n_octs):
            a, b = rng.choice(pair_pool)
            if rng.random() < 0.5:
                a, b = b, a
            others = [e for e in all_e if e != a and e != b]
            chosen = rng.sample(others, n_extra)
            rest_toks = [tok_pos(e) for e in chosen[:half_extra]] + [tok_neg(e) for e in chosen[half_extra:]]
            n_fill = rng.randint(min_fillers, max_fillers)
            fill_toks = [rng.choice(fillers) for _ in range(n_fill)]

            oct_items = (
                ([tok_q_pro(a), tok_pos(a), tok_neg(b)] + rest_toks + fill_toks, 1),
                ([tok_q_con(a), tok_pos(a), tok_neg(b)] + rest_toks + fill_toks, 0),
                ([tok_q_pro(b), tok_pos(a), tok_neg(b)] + rest_toks + fill_toks, 0),
                ([tok_q_con(b), tok_pos(a), tok_neg(b)] + rest_toks + fill_toks, 1),
                ([tok_q_pro(a), tok_neg(a), tok_pos(b)] + rest_toks + fill_toks, 0),
                ([tok_q_con(a), tok_neg(a), tok_pos(b)] + rest_toks + fill_toks, 1),
                ([tok_q_pro(b), tok_neg(a), tok_pos(b)] + rest_toks + fill_toks, 1),
                ([tok_q_con(b), tok_neg(a), tok_pos(b)] + rest_toks + fill_toks, 0),
            )
            for seq, y in oct_items:
                rng.shuffle(seq)
                seqs.append(seq)
                labels.append(y)

        toks, mask = _pad_sequences(seqs, max_len)
        return toks, mask, torch.tensor(labels, dtype=torch.int64)

    tr_tok, tr_mask, tr_y = sample_octs(n_train_octs, train_pairs)
    va_tok, va_mask, va_y = sample_octs(n_val_octs, val_pairs)
    return BindingDataset(
        name="d4_signed",
        vocab_size=vocab_size,
        max_len=max_len,
        train_tokens=tr_tok,
        train_mask=tr_mask,
        train_labels=tr_y,
        val_tokens=va_tok,
        val_mask=va_mask,
        val_labels=va_y,
        meta={
            "n_train": len(tr_y),
            "n_val": len(va_y),
            "n_entities": n_entities,
            "clauses_per_seq": clauses_per_seq,
            "min_fillers": min_fillers,
            "max_fillers": max_fillers,
            "seed": seed,
        },
    )


class _ControlAttention(nn.Module):
    """Anti-leakage control attention replacing PolarAttentionV2 inside _PABlockV2.

    - ``mode == 'zero'``: outputs exact zeros (tests zero-attention / BoW + FFN).
    - ``mode == 'uniform'``: outputs ``out(mean_j(V_j))`` (tests pure ``mean(V)`` pass-through).
    """

    def __init__(self, width: int, heads: int, steps: int, *, control_mode: str):
        super().__init__()
        if control_mode not in ("zero", "uniform"):
            raise ValueError(f"unknown control_mode: {control_mode!r}")
        self.width = width
        self.heads = heads
        self.steps = steps
        self.head_width = width // heads
        self.control_mode = control_mode
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.q_quantizer = None
        self.k_quantizer = None

    def project(self, x: Tensor, valid_mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        invalid = ~valid_mask[None, :, :, None]
        projected = self.qkv(x.masked_fill(invalid, 0)).masked_fill(invalid, 0)
        q, k, v = projected.unflatten(-1, (3, self.heads, self.head_width)).permute(3, 0, 1, 4, 2, 5)
        return q, k, v

    def fit_calibration(self, _uq: Tensor, _uk: Tensor) -> dict:
        return {"q": None, "k": None}

    def forward(self, x: Tensor, valid_mask: Tensor, *, causal: bool = False, diagnostics: bool = False):
        rate = x.new_zeros(())
        if self.control_mode == "zero":
            mixed = torch.zeros_like(x)
            return mixed, rate, None
        _, _, v = self.project(x, valid_mask)
        # Uniform average over valid keys: [T,B,H,L,d_h]
        m = valid_mask[None, :, None, :, None].to(v.dtype)
        denom = m.sum(dim=-2, keepdim=True).clamp_min(1.0)
        mean_v = (v * m).sum(dim=-2, keepdim=True) / denom
        context = mean_v.expand_as(v) * m
        mixed = self.out(context.transpose(2, 3).flatten(3)).masked_fill(~valid_mask[None, :, :, None], 0)
        return mixed, rate, None


def build_arm_model(
    arm_kind: str,
    qk_mode: str,
    mapping: str,
    *,
    vocab_size: int,
    max_len: int,
    seed: int,
) -> nn.Module:
    """Build parameter-matched model for v2, v1, or control arms with shared base init."""
    torch.manual_seed(seed)
    with torch.device("cpu"):
        base = PAClassifierV2(
            vocab_size,
            qk_mode="signed",
            mapping="sinh_cosh",
            steps=4,
            width=128,
            max_len=max_len,
            heads=4,
            ff_width=256,
        )
    shared = {
        k: v.clone()
        for k, v in base.state_dict().items()
        if "q_quantizer" not in k and "k_quantizer" not in k and not k.endswith(".rho") and not k.endswith(".window")
    }

    with torch.device("cpu"):
        if arm_kind == "v2":
            model = PAClassifierV2(
                vocab_size, qk_mode=qk_mode, mapping=mapping, steps=4, width=128, max_len=max_len, heads=4, ff_width=256
            )
        elif arm_kind == "v1":
            model = PAClassifier(
                vocab_size, qk_mode=qk_mode, mapping=mapping, steps=4, width=128, max_len=max_len, heads=4, ff_width=256
            )
        elif arm_kind in ("zero_attn", "uniform_attn"):
            model = PAClassifierV2(
                vocab_size,
                qk_mode="continuous",
                mapping="softmax",
                steps=4,
                width=128,
                max_len=max_len,
                heads=4,
                ff_width=256,
            )
            ctrl = "zero" if arm_kind == "zero_attn" else "uniform"
            model.block.attn = _ControlAttention(128, 4, 4, control_mode=ctrl)
        else:
            raise ValueError(f"unknown arm_kind: {arm_kind!r}")

    model.load_state_dict(shared, strict=False)
    return model


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    tokens_cpu: Tensor,
    mask_cpu: Tensor,
    labels_cpu: Tensor,
    device: torch.device,
    *,
    collect_details: bool = False,
) -> dict:
    model.eval()
    n = len(labels_cpu)
    correct = 0
    nll_sum = 0.0
    q_event = q_den = k_event = k_den = 0.0
    q_pos = q_neg = 0.0
    e_event = e_den = d_event = d_den = 0.0
    cos_mv_sum = 0.0
    cos_mv_cnt = 0
    l1_sum = 0.0
    cancel_sum = 0.0
    rows_sum = 0.0

    for start in range(0, n, BATCH_SIZE):
        stop = min(start + BATCH_SIZE, n)
        x = tokens_cpu[start:stop].to(device)
        m = mask_cpu[start:stop].to(device)
        y = labels_cpu[start:stop].to(device)
        if collect_details:
            logits, _, stats = model(x, m, details=True)
        else:
            logits, _ = model(x, m)
            stats = None
        preds = logits.argmax(dim=-1)
        correct += int((preds == y).sum().item())
        nll_sum += float(F.cross_entropy(logits, y, reduction="sum").item())

        if stats is not None:
            e_event += float(stats["embed"]["event"].sum().item())
            e_den += float(stats["embed"]["denominator"].sum().item())
            d_event += float(stats["deep"]["event"].sum().item())
            d_den += float(stats["deep"]["denominator"].sum().item())
            astats = stats["attention"]
            if astats is not None:
                if astats["q_stats"] is not None:
                    qs, ks = astats["q_stats"], astats["k_stats"]
                    q_event += float(qs["event"].sum().item())
                    q_den += float(qs["denominator"].sum().item())
                    q_pos += float(qs["pos"].sum().item())
                    q_neg += float(qs["neg"].sum().item())
                    k_event += float(ks["event"].sum().item())
                    k_den += float(ks["denominator"].sum().item())
                mixing = astats["mixing"]
                for bdict in mixing["buckets"].values():
                    rows_sum += float(bdict["rows"].sum().item())
                    l1_sum += float(bdict["l1_sum"].sum().item())
                    cancel_sum += float(bdict["cancellation_sum"].sum().item())
                v_t = astats["v"].double()
                ctx_t = astats["context"].double()
                mv = m[None, :, None, :, None].double()
                mean_v = ((v_t * mv).sum(dim=-2, keepdim=True) / mv.sum(dim=-2, keepdim=True).clamp_min(1.0)).expand_as(ctx_t)
                dot_vc = (mean_v * ctx_t).sum(dim=-1)
                nv, nc = mean_v.norm(dim=-1), ctx_t.norm(dim=-1)
                valid_4d = m[None, :, None, :].expand_as(dot_vc) & (nv > 1e-12) & (nc > 1e-12)
                if valid_4d.any().item():
                    cos_mv_sum += float((dot_vc[valid_4d] / (nv[valid_4d] * nc[valid_4d])).sum().item())
                    cos_mv_cnt += int(valid_4d.sum().item())

    out = {
        "acc": correct / n,
        "nll": nll_sum / n,
    }
    if collect_details:
        dl = getattr(model.block.attn, "diff_logit", None)
        lam_list = torch.sigmoid(dl.detach()).cpu().tolist() if dl is not None else None
        out.update(
            {
                "embed_rate": e_event / max(e_den, 1.0),
                "deep_rate": d_event / max(d_den, 1.0),
                "q_rate": (q_event / q_den) if q_den > 0 else None,
                "k_rate": (k_event / k_den) if k_den > 0 else None,
                "q_neg_share": (q_neg / max(q_pos + q_neg, 1.0)) if q_den > 0 else None,
                "l1_mean": (l1_sum / rows_sum) if rows_sum > 0 else None,
                "cancel_mean": (cancel_sum / rows_sum) if rows_sum > 0 else None,
                "cos_meanv_ctx": (cos_mv_sum / cos_mv_cnt) if cos_mv_cnt > 0 else None,
                "diff_lambda": lam_list,
            }
        )
    return out


def train_and_eval_cell(
    dataset: BindingDataset,
    arm_label: str,
    arm_kind: str,
    qk_mode: str,
    mapping: str,
    *,
    seed: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> dict:
    t0 = time.monotonic()
    model = build_arm_model(
        arm_kind, qk_mode, mapping, vocab_size=dataset.vocab_size, max_len=dataset.max_len, seed=seed
    ).to(device)

    # Calibrate on training split only
    calib_n = min(CALIB_ROWS, len(dataset.train_labels))
    model.eval()
    model.calibrate(dataset.train_tokens[:calib_n], dataset.train_mask[:calib_n], batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.optimizer_groups(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)
    n_train = len(dataset.train_labels)
    best_acc = -1.0
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        g = torch.Generator().manual_seed(seed * 1000 + epoch)
        perm = torch.randperm(n_train, generator=g)
        tr_loss = 0.0
        tr_correct = 0
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            x = dataset.train_tokens[idx].to(device)
            m = dataset.train_mask[idx].to(device)
            y = dataset.train_labels[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, rate_loss = model(x, m)
            ce = F.cross_entropy(logits, y)
            loss = ce + REGULARIZER * rate_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            optimizer.step()
            tr_loss += float(ce.detach().item()) * len(y)
            tr_correct += int((logits.detach().argmax(dim=-1) == y).sum().item())
        scheduler.step()

        val_metrics = evaluate_model(
            model, dataset.val_tokens, dataset.val_mask, dataset.val_labels, device, collect_details=False
        )
        history.append(
            {
                "epoch": epoch,
                "train_acc": tr_correct / n_train,
                "train_nll": tr_loss / n_train,
                "val_acc": val_metrics["acc"],
                "val_nll": val_metrics["nll"],
            }
        )
        if val_metrics["acc"] > best_acc:
            best_acc = val_metrics["acc"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Evaluate detailed diagnostics at best val epoch
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_eval = evaluate_model(
        model, dataset.val_tokens, dataset.val_mask, dataset.val_labels, device, collect_details=True
    )
    return {
        "arm": arm_label,
        "arm_kind": arm_kind,
        "qk_mode": qk_mode,
        "mapping": mapping,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_acc": best_eval["acc"],
        "best_val_nll": best_eval["nll"],
        "final_val_acc": history[-1]["val_acc"],
        "final_train_acc": history[-1]["train_acc"],
        "embed_rate": best_eval["embed_rate"],
        "deep_rate": best_eval["deep_rate"],
        "q_rate": best_eval["q_rate"],
        "k_rate": best_eval["k_rate"],
        "q_neg_share": best_eval["q_neg_share"],
        "l1_mean": best_eval["l1_mean"],
        "cancel_mean": best_eval["cancel_mean"],
        "cos_meanv_ctx": best_eval["cos_meanv_ctx"],
        "diff_lambda": best_eval["diff_lambda"],
        "elapsed_seconds": time.monotonic() - t0,
        "history": history,
    }


SANITY_ARMS = (
    ("ctrl:zero_attn", "zero_attn", "continuous", "softmax"),
    ("ctrl:uniform_attn", "uniform_attn", "continuous", "softmax"),
    ("v2:C×softmax", "v2", "continuous", "softmax"),
    ("v2:S×sinh_cosh", "v2", "signed", "sinh_cosh"),
)

FULL_ARMS = (
    ("ctrl:zero_attn", "zero_attn", "continuous", "softmax"),
    ("ctrl:uniform_attn", "uniform_attn", "continuous", "softmax"),
    ("v2:C×softmax", "v2", "continuous", "softmax"),
    ("v2:S×sinh_cosh", "v2", "signed", "sinh_cosh"),
    ("v2:M×sinh_cosh", "v2", "magnitude", "sinh_cosh"),
    ("v2:B×sinh_cosh", "v2", "binary", "sinh_cosh"),
    ("v2:S×softmax", "v2", "signed", "softmax"),
    ("v1:S×pow2_l1", "v1", "signed", "pow2_l1"),
    ("v1:M×pow2_l1", "v1", "magnitude", "pow2_l1"),
)


PHASE2_ARMS = (
    ("v2:S×sinh_cosh_pow2", "v2", "signed", "sinh_cosh_pow2"),
    ("v2:S×sinh_cosh_pow2_t", "v2", "signed", "sinh_cosh_pow2_t"),
    ("v2:S×sinh_cosh_intshift", "v2", "signed", "sinh_cosh_intshift"),
)

SF4_ARMS = (
    ("v2:S×exp2_intshift", "v2", "signed", "exp2_intshift"),
    ("v2:S×polar_diff_pow2_t", "v2", "signed", "polar_diff_pow2_t"),
    ("v2:S×polar_diff_intshift", "v2", "signed", "polar_diff_intshift"),
    ("v2:S×coact_polar_intshift", "v2", "signed", "coact_polar_intshift"),
)
def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D4 Structured Binding Stress Tests")
    parser.add_argument("--task", choices=("d4_swap", "d4_content", "d4_signed", "both"), default="both")
    parser.add_argument("--mode", choices=("sanity", "full", "phase2", "sf4"), default="sanity")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-dir", type=Path, default=Path("PolarAttention/results/pa-d4-v2"))
    args = parser.parse_args()

    device = runner.configure_device(args.device)
    if device.type == "cuda":
        _ = torch.zeros(1, device=device)

    arm_map = {"sanity": SANITY_ARMS, "full": FULL_ARMS, "phase2": PHASE2_ARMS, "sf4": SF4_ARMS}
    arms = arm_map[args.mode]
    seeds = args.seeds if args.seeds is not None else ([0] if args.mode == "sanity" else [0, 1, 2])
    tasks = ["d4_content", "d4_signed"] if args.task == "both" else [args.task]

    builders = {
        "d4_swap": build_d4_swap,
        "d4_content": build_d4_content,
        "d4_signed": build_d4_signed,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    units_dir = args.out_dir / f"units_{args.mode}"
    units_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    all_results: dict[str, dict] = {}
    for task_name in tasks:
        ds = builders[task_name]()
        print(f"\n================ {task_name} (train={ds.meta['n_train']}, val={ds.meta['n_val']}, V={ds.vocab_size}) ================", flush=True)
        per_arm: dict[str, list[dict]] = {a[0]: [] for a in arms}
        for seed in seeds:
            print(f"--- Seed {seed} ---", flush=True)
            for label, kind, qk_mode, mapping in arms:
                safe_arm = label.replace(":", "_").replace("×", "x")
                unit_path = units_dir / f"{task_name}__{safe_arm}__seed{seed}.json"
                if unit_path.is_file():
                    res = json.loads(unit_path.read_text(encoding="utf-8"))
                    cached = " [cached]"
                else:
                    res = train_and_eval_cell(
                        ds, label, kind, qk_mode, mapping, seed=seed, epochs=args.epochs, lr=args.lr, device=device
                    )
                    tmp_path = unit_path.with_suffix(".tmp")
                    tmp_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                    tmp_path.replace(unit_path)
                    cached = ""
                per_arm[label].append(res)
                qr = f"{res['q_rate']:.3f}" if res["q_rate"] is not None else "  NA "
                cmv = f"{res['cos_meanv_ctx']:+.3f}" if res["cos_meanv_ctx"] is not None else "   NA "
                print(
                    f"  {label:18s} | best_val={res['best_val_acc']*100:6.2f}% (ep {res['best_epoch']:2d}) | "
                    f"train={res['final_train_acc']*100:6.2f}% | nll={res['best_val_nll']:.4f} | "
                    f"q_r={qr} | cos(mV,c)={cmv} | {res['elapsed_seconds']:.1f}s{cached}",
                    flush=True,
                )

        summary = {}
        for label, recs in per_arm.items():
            accs = [r["best_val_acc"] for r in recs]
            mean_acc = _mean(accs)
            sd_acc = math.sqrt(sum((a - mean_acc) ** 2 for a in accs) / max(len(accs) - 1, 1)) if len(accs) > 1 else 0.0
            summary[label] = {
                "n_seeds": len(recs),
                "best_val_acc_mean": mean_acc,
                "best_val_acc_sd": sd_acc,
                "best_val_acc_per_seed": accs,
                "best_val_nll_mean": _mean([r["best_val_nll"] for r in recs]),
                "final_train_acc_mean": _mean([r["final_train_acc"] for r in recs]),
                "q_rate_mean": _mean([r["q_rate"] for r in recs]) if recs[0]["q_rate"] is not None else None,
                "k_rate_mean": _mean([r["k_rate"] for r in recs]) if recs[0]["k_rate"] is not None else None,
                "q_neg_share_mean": _mean([r["q_neg_share"] for r in recs]) if recs[0]["q_neg_share"] is not None else None,
                "l1_mean": _mean([r["l1_mean"] for r in recs]) if recs[0]["l1_mean"] is not None else None,
                "cancel_mean": _mean([r["cancel_mean"] for r in recs]) if recs[0]["cancel_mean"] is not None else None,
                "cos_meanv_ctx_mean": _mean([r["cos_meanv_ctx"] for r in recs]) if recs[0]["cos_meanv_ctx"] is not None else None,
            }
        all_results[task_name] = {
            "meta": ds.meta,
            "vocab_size": ds.vocab_size,
            "max_len": ds.max_len,
            "summary": summary,
            "per_arm": per_arm,
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"summary_{args.mode}.json"
    out_path = args.out_dir / fname
    payload = {
        "version": VERSION,
        "mode": args.mode,
        "epochs": args.epochs,
        "lr": args.lr,
        "seeds": seeds,
        "device": runner.device_record(device),
        "elapsed_seconds": time.monotonic() - t_start,
        "tasks": all_results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved D4 ({args.mode}) summary to {out_path} ({payload['elapsed_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
