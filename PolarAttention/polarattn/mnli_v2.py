"""MultiNLI 1.0 real-language 3-class NLI benchmark for PolarAttn v2 (and v1 / controls).

Strictly separates:
  - Internal fit (382,702 rows) & internal val (10,000 stratified rows) split from
    ``multinli_1.0_train.jsonl`` for training, vocabulary fitting, calibration, and
    early stopping / model selection.
  - Held-out ``dev_matched`` (9,815 labeled rows, 5 in-domain genres) and
    ``dev_mismatched`` (9,832 labeled rows, 5 unseen genres), evaluated ONLY when
    ``--eval-dev`` is explicitly passed after model selection on internal val.

Does not modify any frozen v1 files or result directories.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import time

import torch
from polarenc import runner
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import HardQuantizer, PolarAttention, check_mask
from .attention_v2 import PolarAttentionV2
from .d4_binding import _ControlAttention
from .model import _projection_init, _valid_values

VERSION = "pa-mnli-v2-v1"
LABELS = ("entailment", "neutral", "contradiction")
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}
PAD_ID = 0
UNK_ID = 1
SEP_ID = 2

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\w\s]")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for", "with", "by", "as",
        "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that", "these",
        "those", "from", "into", "about", "there", "their", "they", "he", "she", "we", "you", "i",
        ".", ",", "!", "?", ";", ":", "-", "\"", "'", "(", ")",
    }
)
_NEGATION_WORDS = frozenset(
    {
        "not", "no", "never", "nothing", "nobody", "nowhere", "neither", "nor", "none",
        "cannot", "can't", "won't", "don't", "doesn't", "didn't", "isn't", "aren't",
        "wasn't", "weren't", "hasn't", "haven't", "hadn't", "wouldn't", "couldn't",
        "shouldn't", "mustn't", "n't",
    }
)

REGULARIZER = 0.50
CLIP_NORM = 1.0
LR = 1e-3
BATCH_SIZE = 128
CALIB_ROWS = 2048
MAX_PREM = 60
MAX_HYP = 35
MAX_LEN = MAX_PREM + 1 + MAX_HYP  # 96
MAX_VOCAB = 25000
MIN_FREQ = 3


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _has_negation(toks: list[str]) -> bool:
    return any(t in _NEGATION_WORDS or t.endswith("n't") for t in toks)


def _content_overlap(prem_toks: list[str], hyp_toks: list[str]) -> float:
    p_set = {t for t in prem_toks if t not in _STOPWORDS}
    h_set = {t for t in hyp_toks if t not in _STOPWORDS}
    if not h_set:
        return 0.0
    return len(p_set & h_set) / len(h_set)


@dataclass(frozen=True)
class MNLISplit:
    name: str
    tokens: Tensor       # [N, L] int64
    valid_mask: Tensor   # [N, L] bool
    seg_ids: Tensor      # [N, L] int64 (0=prem/sep, 1=hyp)
    prem_mask: Tensor    # [N, L] bool
    hyp_mask: Tensor     # [N, L] bool
    labels: Tensor       # [N] int64
    high_overlap: Tensor # [N] bool
    neg_asym: Tensor     # [N] bool
    genres: tuple[str, ...]


@dataclass(frozen=True)
class MNLIData:
    vocab_size: int
    max_len: int
    fit: MNLISplit
    internal_val: MNLISplit
    dev_matched: MNLISplit | None
    dev_mismatched: MNLISplit | None
    meta: dict


def _read_jsonl(path: Path) -> list[tuple[list[str], list[str], int, str]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            gl = obj.get("gold_label", "-")
            if gl not in LABEL_TO_ID:
                continue
            p_toks = tokenize(obj["sentence1"])
            h_toks = tokenize(obj["sentence2"])
            if not p_toks:
                p_toks = ["<empty>"]
            if not h_toks:
                h_toks = ["<empty>"]
            rows.append((p_toks, h_toks, LABEL_TO_ID[gl], obj.get("genre", "unknown")))
    return rows


def _encode_split(name: str, rows: list[tuple[list[str], list[str], int, str]], vocab: dict[str, int]) -> MNLISplit:
    n = len(rows)
    tokens = torch.zeros((n, MAX_LEN), dtype=torch.int64)
    valid_mask = torch.zeros((n, MAX_LEN), dtype=torch.bool)
    seg_ids = torch.zeros((n, MAX_LEN), dtype=torch.int64)
    prem_mask = torch.zeros((n, MAX_LEN), dtype=torch.bool)
    hyp_mask = torch.zeros((n, MAX_LEN), dtype=torch.bool)
    labels = torch.zeros((n,), dtype=torch.int64)
    high_overlap = torch.zeros((n,), dtype=torch.bool)
    neg_asym = torch.zeros((n,), dtype=torch.bool)
    genres: list[str] = []

    for i, (p_raw, h_raw, y, genre) in enumerate(rows):
        p = p_raw[:MAX_PREM]
        h = h_raw[:MAX_HYP]
        lp, lh = len(p), len(h)
        seq = [vocab.get(t, UNK_ID) for t in p] + [SEP_ID] + [vocab.get(t, UNK_ID) for t in h]
        L = len(seq)
        tokens[i, :L] = torch.tensor(seq, dtype=torch.int64)
        valid_mask[i, :L] = True
        prem_mask[i, :lp] = True
        seg_ids[i, lp + 1 : L] = 1
        hyp_mask[i, lp + 1 : L] = True
        labels[i] = y
        high_overlap[i] = _content_overlap(p_raw, h_raw) >= 0.50
        neg_asym[i] = _has_negation(p_raw) != _has_negation(h_raw)
        genres.append(genre)

    return MNLISplit(
        name=name,
        tokens=tokens,
        valid_mask=valid_mask,
        seg_ids=seg_ids,
        prem_mask=prem_mask,
        hyp_mask=hyp_mask,
        labels=labels,
        high_overlap=high_overlap,
        neg_asym=neg_asym,
        genres=tuple(genres),
    )


def load_mnli(
    data_dir: Path,
    *,
    val_size: int = 10000,
    split_seed: int = 202601,
    load_dev: bool = False,
) -> MNLIData:
    """Load MultiNLI 1.0 with deterministic stratified internal fit/val split.

    Vocabulary is built strictly on ``fit`` rows only. Held-out ``dev_matched``
    and ``dev_mismatched`` are loaded only when ``load_dev=True``.
    """
    cache_dir = data_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_tag = f"v1_val{val_size}_s{split_seed}_dev{int(load_dev)}.pt"
    cache_path = cache_dir / cache_tag
    if cache_path.is_file():
        return torch.load(cache_path, weights_only=False)

    train_rows = _read_jsonl(data_dir / "multinli_1.0_train.jsonl")
    # Stratified split by (genre, label)
    by_stratum: dict[tuple[str, int], list[int]] = {}
    for idx, (_, _, y, g) in enumerate(train_rows):
        by_stratum.setdefault((g, y), []).append(idx)

    rng = random.Random(split_seed)
    val_indices: set[int] = set()
    total_train = len(train_rows)
    for key in sorted(by_stratum):
        idxs = list(by_stratum[key])
        rng.shuffle(idxs)
        k = round(val_size * len(idxs) / total_train)
        val_indices.update(idxs[:k])

    fit_rows = [row for idx, row in enumerate(train_rows) if idx not in val_indices]
    val_rows = [row for idx, row in enumerate(train_rows) if idx in val_indices]

    # Fit vocabulary strictly on fit_rows
    counter: Counter[str] = Counter()
    for p_toks, h_toks, _, _ in fit_rows:
        counter.update(p_toks)
        counter.update(h_toks)
    vocab: dict[str, int] = {}
    next_id = 3  # 0=PAD, 1=UNK, 2=SEP
    for word, freq in counter.most_common():
        if freq < MIN_FREQ or next_id >= MAX_VOCAB:
            break
        vocab[word] = next_id
        next_id += 1
    vocab_size = next_id

    fit_split = _encode_split("fit", fit_rows, vocab)
    val_split = _encode_split("internal_val", val_rows, vocab)
    dev_m = _encode_split("dev_matched", _read_jsonl(data_dir / "multinli_1.0_dev_matched.jsonl"), vocab) if load_dev else None
    dev_mm = _encode_split("dev_mismatched", _read_jsonl(data_dir / "multinli_1.0_dev_mismatched.jsonl"), vocab) if load_dev else None

    data = MNLIData(
        vocab_size=vocab_size,
        max_len=MAX_LEN,
        fit=fit_split,
        internal_val=val_split,
        dev_matched=dev_m,
        dev_mismatched=dev_mm,
        meta={
            "n_fit": len(fit_rows),
            "n_internal_val": len(val_rows),
            "n_dev_matched": len(dev_m.labels) if dev_m is not None else None,
            "n_dev_mismatched": len(dev_mm.labels) if dev_mm is not None else None,
            "vocab_size": vocab_size,
            "max_len": MAX_LEN,
            "split_seed": split_seed,
        },
    )
    torch.save(data, cache_path)
    return data


class _NLIBlock(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        steps: int,
        ff_width: int,
        *,
        arm_kind: str,
        qk_mode: str,
        mapping: str,
    ):
        super().__init__()
        self.attn_norm = nn.LayerNorm(width)
        if arm_kind == "v2":
            self.attn = PolarAttentionV2(width, heads, steps, qk_mode=qk_mode, mapping=mapping)
        elif arm_kind == "v1":
            self.attn = PolarAttention(width, heads, steps, qk_mode=qk_mode, mapping=mapping)
        elif arm_kind in ("zero_attn", "hyp_only"):
            self.attn = _ControlAttention(width, heads, steps, control_mode="zero")
        elif arm_kind == "uniform_attn":
            self.attn = _ControlAttention(width, heads, steps, control_mode="uniform")
        else:
            raise ValueError(f"unknown arm_kind: {arm_kind!r}")
        self.ff_norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, ff_width)
        self.fc2 = nn.Linear(ff_width, width)

    def forward(self, spikes: Tensor, mask: Tensor, *, diagnostics: bool = False):
        mixed, rate, stats = self.attn(self.attn_norm(spikes), mask, causal=False, diagnostics=diagnostics)
        x = spikes + mixed
        x = x + self.fc2(F.gelu(self.fc1(self.ff_norm(x))))
        return x.masked_fill(~mask[None, :, :, None], 0), rate, stats


class MNLIClassifier(nn.Module):
    """2-layer Pre-LN PolarAttn v2/v1/control pair classifier with hard binary endpoints.

    Consumes ONLY hard binary ``deep`` codes via segment-separated mean pooling
    ``[mean(deep_premise), mean(deep_hypothesis)] -> Linear(2*T*d, 3)``.
    For ``arm_kind == 'hyp_only'``, premise tokens are masked out completely so
    only hypothesis tokens enter the encoder and readout.
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        arm_kind: str,
        qk_mode: str,
        mapping: str,
        n_layers: int = 2,
        steps: int = 4,
        width: int = 128,
        max_len: int = MAX_LEN,
        heads: int = 4,
        ff_width: int = 256,
        num_classes: int = 3,
    ):
        super().__init__()
        self.arm_kind = arm_kind
        self.qk_mode = qk_mode
        self.mapping = mapping
        self.n_layers = n_layers
        self.steps = steps
        self.width = width
        self.max_len = max_len
        self.heads = heads
        self.ff_width = ff_width

        self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=PAD_ID)
        self.segment_embedding = nn.Embedding(2, width)
        self.position_embedding = nn.Embedding(max_len, width)
        nn.init.normal_(self.token_embedding.weight, std=1.0)
        nn.init.normal_(self.segment_embedding.weight, std=0.5)
        nn.init.normal_(self.position_embedding.weight, std=0.3)
        with torch.no_grad():
            self.token_embedding.weight[PAD_ID].zero_()

        self.embed_projection = nn.Linear(width, steps * width)
        _projection_init(self.embed_projection)
        self.embed = HardQuantizer((steps,), "binary")

        self.blocks = nn.ModuleList(
            [
                _NLIBlock(width, heads, steps, ff_width, arm_kind=arm_kind, qk_mode=qk_mode, mapping=mapping)
                for _ in range(n_layers)
            ]
        )
        self.deep_projection = nn.Linear(width, width)
        _projection_init(self.deep_projection)
        self.deep = HardQuantizer((steps,), "binary")
        self.head = nn.Linear(2 * steps * width, num_classes)

    def _effective_masks(
        self, valid_mask: Tensor, prem_mask: Tensor, hyp_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.arm_kind == "hyp_only":
            # Mask out premise completely so only hypothesis tokens are visible.
            return hyp_mask, torch.zeros_like(prem_mask), hyp_mask
        return valid_mask, prem_mask, hyp_mask

    def _embed_u(self, ids: Tensor, seg_ids: Tensor, mask: Tensor, hyp_mask: Tensor) -> Tensor:
        safe_ids = ids.masked_fill(~mask, PAD_ID)
        safe_seg = seg_ids.masked_fill(~mask, 0)
        # Segment-local position indices (0..lp-1 for premise, 0..lh-1 for hypothesis)
        # so hypothesis positions never depend on premise length (also ensures exact
        # premise invariance for ctrl:hyp_only).
        pos_idx = torch.arange(ids.shape[1], device=ids.device)[None, :].expand_as(ids)
        hyp_start = hyp_mask.to(torch.int64).argmax(dim=1, keepdim=True)
        local_pos = torch.where(hyp_mask, (pos_idx - hyp_start).clamp_min(0), pos_idx).masked_fill(~mask, 0)
        x = (
            self.token_embedding(safe_ids)
            + self.segment_embedding(safe_seg)
            + self.position_embedding(local_pos)
        )
        u = self.embed_projection(x.masked_fill(~mask[:, :, None], 0))
        return u.unflatten(-1, (self.steps, self.width)).permute(2, 0, 1, 3).contiguous()

    def forward(
        self,
        ids: Tensor,
        valid_mask: Tensor,
        seg_ids: Tensor,
        prem_mask: Tensor,
        hyp_mask: Tensor,
        *,
        details: bool = False,
    ):
        eff_mask, eff_prem, eff_hyp = self._effective_masks(valid_mask, prem_mask, hyp_mask)
        check_mask(eff_mask, ids.shape[0], ids.shape[1], ids.device)
        emb, ef, estats = self.embed(self._embed_u(ids, seg_ids, eff_mask, eff_hyp), eff_mask, diagnostics=details)

        x = emb
        attn_rates = []
        block_stats = []
        for blk in self.blocks:
            x, arate, astats = blk(x, eff_mask, diagnostics=details)
            attn_rates.append(arate)
            if details:
                block_stats.append(astats)

        deep, df, dstats = self.deep(self.deep_projection(x), eff_mask, diagnostics=details)
        denom = eff_mask.sum() * self.width
        erate = (ef.sum(dim=(1, 2, 3)) / denom - 0.20).abs().mean()
        drate = (df.sum(dim=(1, 2, 3)) / denom - 0.20).abs().mean()
        arate_mean = sum(attn_rates) / len(attn_rates)

        # Segment-separated mean pooling over hard binary deep codes [T,B,L,d]
        pm = eff_prem[None, :, :, None].to(deep.dtype)
        hm = eff_hyp[None, :, :, None].to(deep.dtype)
        p_den = eff_prem.sum(dim=1).clamp_min(1)[None, :, None].to(deep.dtype)
        h_den = eff_hyp.sum(dim=1).clamp_min(1)[None, :, None].to(deep.dtype)
        p_pool = (deep * pm).sum(dim=2) / p_den  # [T,B,d]
        h_pool = (deep * hm).sum(dim=2) / h_den  # [T,B,d]
        if self.arm_kind == "hyp_only":
            p_pool = torch.zeros_like(p_pool)
        feats = torch.cat([p_pool.transpose(0, 1).flatten(1), h_pool.transpose(0, 1).flatten(1)], dim=-1)
        logits = self.head(feats)

        rate_loss = erate + arate_mean + drate
        if details:
            return logits, rate_loss, {"embed": estats, "blocks": block_stats, "deep": dstats}
        return logits, rate_loss

    @torch.no_grad()
    def calibrate(self, split: MNLISplit, *, max_rows: int = CALIB_ROWS, batch_size: int = BATCH_SIZE) -> None:
        device = self.token_embedding.weight.device
        n = min(max_rows, len(split.labels))

        def batches():
            for start in range(0, n, batch_size):
                stop = min(start + batch_size, n)
                ids = split.tokens[start:stop].to(device)
                vm = split.valid_mask[start:stop].to(device)
                sg = split.seg_ids[start:stop].to(device)
                pm = split.prem_mask[start:stop].to(device)
                hm = split.hyp_mask[start:stop].to(device)
                eff_mask, _, eff_hyp = self._effective_masks(vm, pm, hm)
                yield ids, sg, eff_mask, eff_hyp

        embed_vals = torch.cat([_valid_values(self._embed_u(ids, sg, m, hm), m) for ids, sg, m, hm in batches()], dim=-1)
        self.embed.fit_values(embed_vals)
        del embed_vals

        # Sequential layer-by-layer calibration
        for layer_idx, blk in enumerate(self.blocks):
            if blk.attn.q_quantizer is not None:
                q_vals, k_vals = [], []
                for ids, sg, m, hm in batches():
                    x = self.embed(self._embed_u(ids, sg, m, hm), m)[0]
                    for prev in self.blocks[:layer_idx]:
                        x, _, _ = prev(x, m)
                    uq, uk, _ = blk.attn.project(blk.attn_norm(x), m)
                    q_vals.append(_valid_values(uq, m))
                    k_vals.append(_valid_values(uk, m))
                blk.attn.fit_calibration(torch.cat(q_vals, dim=-1), torch.cat(k_vals, dim=-1))
                del q_vals, k_vals

        deep_vals = []
        for ids, sg, m, hm in batches():
            x = self.embed(self._embed_u(ids, sg, m, hm), m)[0]
            for blk in self.blocks:
                x, _, _ = blk(x, m)
            deep_vals.append(_valid_values(self.deep_projection(x), m))
        self.deep.fit_values(torch.cat(deep_vals, dim=-1))

    def optimizer_groups(self) -> list[dict]:
        decay = {id(m.weight) for m in self.modules() if isinstance(m, (nn.Linear, nn.Embedding))}
        with_decay, without_decay = [], []
        for param in self.parameters():
            (with_decay if id(param) in decay else without_decay).append(param)
        return [{"params": with_decay, "weight_decay": 0.01}, {"params": without_decay, "weight_decay": 0.0}]


def build_mnli_model(
    arm_kind: str,
    qk_mode: str,
    mapping: str,
    *,
    vocab_size: int,
    seed: int,
    n_layers: int = 2,
) -> MNLIClassifier:
    """Instantiate MNLIClassifier with paired shared base weights across all arms."""
    torch.manual_seed(seed)
    with torch.device("cpu"):
        base = MNLIClassifier(
            vocab_size, arm_kind="v2", qk_mode="signed", mapping="sinh_cosh", n_layers=n_layers
        )
    shared = {
        k: v.clone()
        for k, v in base.state_dict().items()
        if "q_quantizer" not in k and "k_quantizer" not in k and not k.endswith(".rho") and not k.endswith(".window")
    }
    with torch.device("cpu"):
        model = MNLIClassifier(
            vocab_size, arm_kind=arm_kind, qk_mode=qk_mode, mapping=mapping, n_layers=n_layers
        )
    model.load_state_dict(shared, strict=False)
    return model


@torch.no_grad()
def evaluate_mnli(
    model: MNLIClassifier,
    split: MNLISplit,
    device: torch.device,
    *,
    collect_details: bool = False,
) -> dict:
    model.eval()
    n = len(split.labels)
    preds_all = torch.empty(n, dtype=torch.int64)
    nll_sum = 0.0

    # Layer-aggregated attention stats
    q_ev = q_den = k_ev = k_den = q_pos = q_neg = 0.0
    e_ev = e_den = d_ev = d_den = 0.0
    l1_sum = cancel_sum = rows_sum = 0.0
    cos_mv_sum = 0.0
    cos_mv_cnt = 0

    for start in range(0, n, BATCH_SIZE):
        stop = min(start + BATCH_SIZE, n)
        ids = split.tokens[start:stop].to(device)
        vm = split.valid_mask[start:stop].to(device)
        sg = split.seg_ids[start:stop].to(device)
        pm = split.prem_mask[start:stop].to(device)
        hm = split.hyp_mask[start:stop].to(device)
        y = split.labels[start:stop].to(device)
        if collect_details:
            logits, _, stats = model(ids, vm, sg, pm, hm, details=True)
        else:
            logits, _ = model(ids, vm, sg, pm, hm)
            stats = None
        preds_all[start:stop] = logits.argmax(dim=-1).cpu()
        nll_sum += float(F.cross_entropy(logits, y, reduction="sum").item())

        if stats is not None:
            e_ev += float(stats["embed"]["event"].sum().item())
            e_den += float(stats["embed"]["denominator"].sum().item())
            d_ev += float(stats["deep"]["event"].sum().item())
            d_den += float(stats["deep"]["denominator"].sum().item())
            for astats in stats["blocks"]:
                if astats is None:
                    continue
                if astats["q_stats"] is not None:
                    qs, ks = astats["q_stats"], astats["k_stats"]
                    q_ev += float(qs["event"].sum().item())
                    q_den += float(qs["denominator"].sum().item())
                    q_pos += float(qs["pos"].sum().item())
                    q_neg += float(qs["neg"].sum().item())
                    k_ev += float(ks["event"].sum().item())
                    k_den += float(ks["denominator"].sum().item())
                mixing = astats["mixing"]
                for bdict in mixing["buckets"].values():
                    rows_sum += float(bdict["rows"].sum().item())
                    l1_sum += float(bdict["l1_sum"].sum().item())
                    cancel_sum += float(bdict["cancellation_sum"].sum().item())
                v_t = astats["v"].double()
                ctx_t = astats["context"].double()
                mv = vm[None, :, None, :, None].double()
                mean_v = ((v_t * mv).sum(dim=-2, keepdim=True) / mv.sum(dim=-2, keepdim=True).clamp_min(1.0)).expand_as(ctx_t)
                dot_vc = (mean_v * ctx_t).sum(dim=-1)
                nv, nc = mean_v.norm(dim=-1), ctx_t.norm(dim=-1)
                valid_4d = vm[None, :, None, :].expand_as(dot_vc) & (nv > 1e-12) & (nc > 1e-12)
                if valid_4d.any().item():
                    cos_mv_sum += float((dot_vc[valid_4d] / (nv[valid_4d] * nc[valid_4d])).sum().item())
                    cos_mv_cnt += int(valid_4d.sum().item())

    y_true = split.labels
    correct = preds_all == y_true

    def slice_acc(mask_1d: Tensor) -> float:
        cnt = int(mask_1d.sum().item())
        return float(correct[mask_1d].float().mean().item()) if cnt > 0 else float("nan")

    per_class = {name: slice_acc(y_true == cid) for cid, name in enumerate(LABELS)}
    # High-overlap contradiction specifically tests lexical-overlap contradiction trap
    ho_contra = split.high_overlap & (y_true == LABEL_TO_ID["contradiction"])
    ho_entail = split.high_overlap & (y_true == LABEL_TO_ID["entailment"])

    out = {
        "acc": float(correct.float().mean().item()),
        "nll": nll_sum / n,
        "high_overlap_acc": slice_acc(split.high_overlap),
        "high_overlap_n": int(split.high_overlap.sum().item()),
        "high_overlap_contra_acc": slice_acc(ho_contra),
        "high_overlap_entail_acc": slice_acc(ho_entail),
        "neg_asym_acc": slice_acc(split.neg_asym),
        "neg_asym_n": int(split.neg_asym.sum().item()),
        "per_class_acc": per_class,
    }
    if collect_details:
        # Per-genre breakdown
        genres_unique = sorted(set(split.genres))
        per_genre = {}
        for g in genres_unique:
            g_mask = torch.tensor([x == g for x in split.genres], dtype=torch.bool)
            per_genre[g] = slice_acc(g_mask)
        out.update(
            {
                "per_genre_acc": per_genre,
                "embed_rate": e_ev / max(e_den, 1.0),
                "deep_rate": d_ev / max(d_den, 1.0),
                "q_rate": (q_ev / q_den) if q_den > 0 else None,
                "k_rate": (k_ev / k_den) if k_den > 0 else None,
                "q_neg_share": (q_neg / max(q_pos + q_neg, 1.0)) if q_den > 0 else None,
                "l1_mean": (l1_sum / rows_sum) if rows_sum > 0 else None,
                "cancel_mean": (cancel_sum / rows_sum) if rows_sum > 0 else None,
                "cos_meanv_ctx": (cos_mv_sum / cos_mv_cnt) if cos_mv_cnt > 0 else None,
            }
        )
    return out


def train_and_eval_mnli(
    data: MNLIData,
    arm_label: str,
    arm_kind: str,
    qk_mode: str,
    mapping: str,
    *,
    seed: int,
    max_steps: int,
    eval_every: int,
    lr: float,
    n_layers: int,
    device: torch.device,
    eval_dev: bool,
) -> dict:
    t0 = time.monotonic()
    model = build_mnli_model(
        arm_kind, qk_mode, mapping, vocab_size=data.vocab_size, seed=seed, n_layers=n_layers
    ).to(device)
    model.eval()
    model.calibrate(data.fit, max_rows=CALIB_ROWS, batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.optimizer_groups(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=lr * 0.1)

    fit = data.fit
    n_fit = len(fit.labels)
    best_val_acc = -1.0
    best_step = 0
    best_state = None
    history = []

    step = 0
    epoch = 0
    model.train()
    while step < max_steps:
        epoch += 1
        g = torch.Generator().manual_seed(seed * 10000 + epoch)
        perm = torch.randperm(n_fit, generator=g)
        for start in range(0, n_fit, BATCH_SIZE):
            if step >= max_steps:
                break
            idx = perm[start : start + BATCH_SIZE]
            if len(idx) < 2:
                continue
            ids = fit.tokens[idx].to(device)
            vm = fit.valid_mask[idx].to(device)
            sg = fit.seg_ids[idx].to(device)
            pm = fit.prem_mask[idx].to(device)
            hm = fit.hyp_mask[idx].to(device)
            y = fit.labels[idx].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, rate_loss = model(ids, vm, sg, pm, hm)
            ce = F.cross_entropy(logits, y)
            loss = ce + REGULARIZER * rate_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % eval_every == 0 or step == max_steps:
                val_m = evaluate_mnli(model, data.internal_val, device, collect_details=False)
                history.append(
                    {
                        "step": step,
                        "val_acc": val_m["acc"],
                        "val_nll": val_m["nll"],
                        "high_overlap_acc": val_m["high_overlap_acc"],
                        "neg_asym_acc": val_m["neg_asym_acc"],
                    }
                )
                if val_m["acc"] > best_val_acc:
                    best_val_acc = val_m["acc"]
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.train()

    # Load best internal-val checkpoint for final detailed audit
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_final = evaluate_mnli(model, data.internal_val, device, collect_details=True)
    dev_m_res = evaluate_mnli(model, data.dev_matched, device, collect_details=True) if (eval_dev and data.dev_matched is not None) else None
    dev_mm_res = evaluate_mnli(model, data.dev_mismatched, device, collect_details=True) if (eval_dev and data.dev_mismatched is not None) else None

    return {
        "arm": arm_label,
        "arm_kind": arm_kind,
        "qk_mode": qk_mode,
        "mapping": mapping,
        "seed": seed,
        "n_layers": n_layers,
        "max_steps": max_steps,
        "best_step": best_step,
        "elapsed_seconds": time.monotonic() - t0,
        "internal_val": val_final,
        "dev_matched": dev_m_res,
        "dev_mismatched": dev_mm_res,
        "history": history,
    }


PILOT_ARMS = (
    ("ctrl:hyp_only", "hyp_only", "continuous", "softmax"),
    ("ctrl:zero_attn", "zero_attn", "continuous", "softmax"),
    ("ctrl:uniform_attn", "uniform_attn", "continuous", "softmax"),
    ("v2:C×softmax", "v2", "continuous", "softmax"),
    ("v2:S×sinh_cosh", "v2", "signed", "sinh_cosh"),
)

FULL_ARMS = (
    ("ctrl:hyp_only", "hyp_only", "continuous", "softmax"),
    ("ctrl:zero_attn", "zero_attn", "continuous", "softmax"),
    ("ctrl:uniform_attn", "uniform_attn", "continuous", "softmax"),
    ("v2:C×softmax", "v2", "continuous", "softmax"),
    ("v2:S×sinh_cosh", "v2", "signed", "sinh_cosh"),
    ("v2:M×sinh_cosh", "v2", "magnitude", "sinh_cosh"),
    ("v2:B×sinh_cosh", "v2", "binary", "sinh_cosh"),
    ("v2:S×softmax", "v2", "signed", "softmax"),
    ("v2:S×sinh_cosh_pow2_t", "v2", "signed", "sinh_cosh_pow2_t"),
    ("v1:S×pow2_l1", "v1", "signed", "pow2_l1"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="MultiNLI 1.0 PolarAttn v2 benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path("PolarAttention/data/multinli_1.0"))
    parser.add_argument("--out-dir", type=Path, default=Path("PolarAttention/results/pa-mnli-v2"))
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--max-steps", type=int, default=4500)
    parser.add_argument("--eval-every", type=int, default=750)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--eval-dev", action="store_true")
    args = parser.parse_args()

    device = runner.configure_device(args.device)
    if device.type == "cuda":
        _ = torch.zeros(1, device=device)

    data = load_mnli(args.data_dir, load_dev=args.eval_dev)
    print(f"Loaded MNLI: {data.meta}", flush=True)

    arms = PILOT_ARMS if args.mode == "pilot" else FULL_ARMS
    seeds = args.seeds if args.seeds is not None else ([0] if args.mode == "pilot" else [0, 1, 2])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    units_dir = args.out_dir / f"units_{args.mode}_L{args.n_layers}_s{args.max_steps}"
    units_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    per_arm: dict[str, list[dict]] = {a[0]: [] for a in arms}
    for seed in seeds:
        print(f"\n=== MNLI {args.mode} | Seed {seed} | layers={args.n_layers} | steps={args.max_steps} ===", flush=True)
        for label, kind, qk_mode, mapping in arms:
            safe_arm = label.replace(":", "_").replace("×", "x")
            unit_path = units_dir / f"{safe_arm}__seed{seed}.json"
            if unit_path.is_file():
                res = json.loads(unit_path.read_text(encoding="utf-8"))
                cached = " [cached]"
            else:
                res = train_and_eval_mnli(
                    data,
                    label,
                    kind,
                    qk_mode,
                    mapping,
                    seed=seed,
                    max_steps=args.max_steps,
                    eval_every=args.eval_every,
                    lr=args.lr,
                    n_layers=args.n_layers,
                    device=device,
                    eval_dev=args.eval_dev,
                )
                tmp = unit_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                tmp.replace(unit_path)
                cached = ""
            per_arm[label].append(res)
            iv = res["internal_val"]
            qr = f"{iv['q_rate']:.3f}" if iv["q_rate"] is not None else " NA  "
            cmv = f"{iv['cos_meanv_ctx']:+.3f}" if iv["cos_meanv_ctx"] is not None else "  NA  "
            dev_str = ""
            if res["dev_matched"] is not None and res["dev_mismatched"] is not None:
                dev_str = (
                    f" | dev_m={res['dev_matched']['acc']*100:5.2f}%"
                    f" dev_mm={res['dev_mismatched']['acc']*100:5.2f}%"
                )
            print(
                f"  {label:22s} | val={iv['acc']*100:5.2f}% (st {res['best_step']:4d}) | "
                f"nll={iv['nll']:.4f} | ho={iv['high_overlap_acc']*100:5.2f}% "
                f"(C={iv['high_overlap_contra_acc']*100:5.2f}%) | neg={iv['neg_asym_acc']*100:5.2f}% | "
                f"q_r={qr} | cos={cmv}{dev_str} | {res['elapsed_seconds']:.1f}s{cached}",
                flush=True,
            )

    out_path = args.out_dir / f"summary_{args.mode}_L{args.n_layers}_s{args.max_steps}.json"
    payload = {
        "version": VERSION,
        "mode": args.mode,
        "n_layers": args.n_layers,
        "max_steps": args.max_steps,
        "eval_every": args.eval_every,
        "lr": args.lr,
        "seeds": seeds,
        "eval_dev": args.eval_dev,
        "device": runner.device_record(device),
        "data_meta": data.meta,
        "elapsed_seconds": time.monotonic() - t0,
        "per_arm": per_arm,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved MNLI ({args.mode}) summary to {out_path} ({payload['elapsed_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
