"""E1: Byte-level Causal Language Modeling for PolarAttn v2 (and v1 / controls).

Follows Docs/Plans/PA-E2E_全流程测试方案.md §3 (E1):
  - Fixed UTF-8 byte vocabulary (size 259): PAD=0, BOS=1, EOS=2, bytes 0..255 -> 3..258.
  - Strictly author/work-disjoint public-domain English corpus (17 distinct pre-1925
    authors: 11 train, 3 internal_val, 3 sealed heldout_test).
  - Non-overlapping target blocks of 32 bytes with up to 32 bytes left context
    (max window length L=64); every body byte and EOS is scored exactly once,
    zero cross-document windowing.
  - Hard binary endpoints + 2 causal Pre-LN PolarAttn v2/v1/control blocks +
    slot-concatenated per-position linear LM head (no continuous readout bypass).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import time
import urllib.request

import torch
from polarenc import runner
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import HardQuantizer, PolarAttention, check_mask
from .attention_v2 import PolarAttentionV2
from .model import _projection_init, _valid_values

VERSION = "pa-e1-byte-lm-v1"
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = 3
VOCAB_SIZE = 259
WINDOW_LEN = 64
TARGET_STRIDE = 32

REGULARIZER = 0.50
CLIP_NORM = 1.0
LR = 1e-3
WARMUP_STEPS = 300
BATCH_SIZE = 64
CALIB_WINDOWS = 512

# Pre-registered strictly author-disjoint pre-1925 public-domain English corpus (GITenberg UTF-8).
CORPUS_SPECS: tuple[tuple[str, str, str, str], ...] = (
    # (split, work_id, author_year, url)
    ("train", "austen_pride_1342", "Jane Austen (1813)", "https://raw.githubusercontent.com/GITenberg/Pride-and-Prejudice_1342/master/1342-0.txt"),
    ("train", "dickens_two_cities_98", "Charles Dickens (1859)", "https://raw.githubusercontent.com/GITenberg/A-Tale-of-Two-Cities_98/master/98-0.txt"),
    ("train", "stoker_dracula_345", "Bram Stoker (1897)", "https://raw.githubusercontent.com/GITenberg/Dracula_345/master/345.txt"),
    ("train", "defoe_crusoe_521", "Daniel Defoe (1719)", "https://raw.githubusercontent.com/GITenberg/The-Life-and-Adventures-of-Robinson-Crusoe_521/master/521-0.txt"),
    ("train", "twain_huck_76", "Mark Twain (1884)", "https://raw.githubusercontent.com/GITenberg/Adventures-of-Huckleberry-Finn_76/master/76-0.txt"),
    ("train", "swift_gulliver_829", "Jonathan Swift (1726)", "https://raw.githubusercontent.com/GITenberg/Gulliver-s-Travels_829/master/829-0.txt"),
    ("train", "hawthorne_scarlet_25344", "Nathaniel Hawthorne (1850)", "https://raw.githubusercontent.com/GITenberg/The-Scarlet-Letter_25344/master/25344-0.txt"),
    ("train", "shelley_frankenstein_84", "Mary Shelley (1818)", "https://raw.githubusercontent.com/GITenberg/Frankenstein_84/master/84-0.txt"),
    ("train", "verne_80days_103", "Jules Verne PD tr. (1872)", "https://raw.githubusercontent.com/GITenberg/Around-the-World-in-80-Days_103/master/103.txt"),
    ("train", "conrad_darkness_219", "Joseph Conrad (1899)", "https://raw.githubusercontent.com/GITenberg/Heart-of-Darkness_219/master/219-0.txt"),
    ("train", "carroll_alice_11", "Lewis Carroll (1865)", "https://raw.githubusercontent.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/master/11-0.txt"),
    ("internal_val", "doyle_sherlock_1661", "Arthur Conan Doyle (1892)", "https://raw.githubusercontent.com/GITenberg/The-Adventures-of-Sherlock-Holmes_1661/master/1661.txt"),
    ("internal_val", "stevenson_treasure_120", "Robert Louis Stevenson (1883)", "https://raw.githubusercontent.com/GITenberg/Treasure-Island_120/master/120-0.txt"),
    ("internal_val", "james_turn_screw_209", "Henry James (1898)", "https://raw.githubusercontent.com/GITenberg/The-Turn-of-the-Screw_209/master/209-0.txt"),
    ("heldout_test", "wilde_dorian_174", "Oscar Wilde (1890)", "https://raw.githubusercontent.com/GITenberg/The-Picture-of-Dorian-Gray_174/master/174.txt"),
    ("heldout_test", "wells_war_worlds_36", "H. G. Wells (1898)", "https://raw.githubusercontent.com/GITenberg/The-War-of-the-Worlds_36/master/36-0.txt"),
    ("heldout_test", "london_call_wild_215", "Jack London (1903)", "https://raw.githubusercontent.com/GITenberg/The-Call-of-the-Wild_215/master/215-0.txt"),
)

_START_RE = re.compile(r"\*\*\*\s*START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE | re.DOTALL)
_END_RE = re.compile(r"\*\*\*\s*END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*", re.IGNORECASE | re.DOTALL)


def strip_gutenberg(raw_text: str) -> str:
    """Deterministically strip Gutenberg boilerplate and normalize line endings."""
    text = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    m_start = _START_RE.search(text)
    if m_start:
        text = text[m_start.end() :]
    m_end = _END_RE.search(text)
    if m_end:
        text = text[: m_end.start()]
    return text.strip()


def encode_document_windows(
    raw_bytes: bytes,
    *,
    window_len: int = WINDOW_LEN,
    stride: int = TARGET_STRIDE,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Encode a single document into E1 overlapping-context, non-overlapping-target windows.

    Stream: ``s = [BOS] + [b + 3 for b in raw_bytes] + [EOS]`` of length ``N + 1``
    (where ``N = len(raw_bytes) + 1`` is the total number of scored targets: all body
    bytes plus trailing EOS).

    For block ``k = 0, 1, ...``:
      - target span ``[a, b)`` with ``a = stride * k + 1``, ``b = min(stride * (k + 1), N) + 1``
        (equivalently target indices ``a .. b-1`` in ``s``, inclusive ``a`` to ``min(stride*(k+1), N)``).
      - input span ``[start, end)`` with ``start = max(0, a - (window_len - stride) - 1)`` ...
        Let's match PA-E2E §3 exact indexing:
          targets are ``s[a] .. s[b_incl]`` where ``a = 32*k + 1``, ``b_incl = min(32*(k+1), N)``;
          inputs are ``s[inp_start : b_incl]`` where ``inp_start = max(0, 32*k - 32)``;
          so input position ``p`` holds ``s[inp_start + p]`` and predicts ``s[inp_start + p + 1]``!
          The length of inputs is ``L = b_incl - inp_start <= 64``.
          A position ``p`` is scored iff ``inp_start + p + 1 >= a`` (equivalently ``p >= a - 1 - inp_start``).

    Returns ``(inputs, targets, valid_mask, target_mask)`` each of shape ``[num_windows, window_len]``.
    """
    if window_len < stride or stride < 1:
        raise ValueError("window_len must be >= stride >= 1")
    stream = [BOS_ID] + [b + BYTE_OFFSET for b in raw_bytes] + [EOS_ID]
    n_targets = len(stream) - 1  # len(raw_bytes) body bytes + 1 EOS
    left_ctx = window_len - stride

    inputs_list = []
    targets_list = []
    valid_list = []
    tmask_list = []

    k = 0
    while True:
        a = stride * k + 1
        if a > n_targets:
            break
        b_incl = min(stride * (k + 1), n_targets)
        inp_start = max(0, stride * k - left_ctx)
        inp_seq = stream[inp_start:b_incl]
        tgt_seq = stream[inp_start + 1 : b_incl + 1]
        L = len(inp_seq)
        if L > window_len:
            raise AssertionError(f"window length {L} exceeds {window_len}")

        inp_row = [PAD_ID] * window_len
        tgt_row = [PAD_ID] * window_len
        val_row = [False] * window_len
        tmk_row = [False] * window_len

        score_from = (a - 1) - inp_start
        for p in range(L):
            inp_row[p] = inp_seq[p]
            tgt_row[p] = tgt_seq[p]
            val_row[p] = True
            if p >= score_from:
                tmk_row[p] = True

        inputs_list.append(inp_row)
        targets_list.append(tgt_row)
        valid_list.append(val_row)
        tmask_list.append(tmk_row)
        k += 1

    return (
        torch.tensor(inputs_list, dtype=torch.int64),
        torch.tensor(targets_list, dtype=torch.int64),
        torch.tensor(valid_list, dtype=torch.bool),
        torch.tensor(tmask_list, dtype=torch.bool),
    )


@dataclass(frozen=True)
class ByteLMSplit:
    name: str
    inputs: Tensor       # [W, L] int64
    targets: Tensor      # [W, L] int64
    valid_mask: Tensor   # [W, L] bool
    target_mask: Tensor  # [W, L] bool
    work_names: tuple[str, ...]
    work_window_counts: tuple[int, ...]


@dataclass(frozen=True)
class E1Data:
    train: ByteLMSplit
    internal_val: ByteLMSplit
    heldout_test: ByteLMSplit | None
    unigram_log_probs: Tensor  # [259] float64 log P(y) fitted on train scored targets
    manifest: dict


def prepare_corpus(data_dir: Path, *, load_test: bool = False) -> E1Data:
    """Download/verify the 17-author PD corpus and build E1 window tensors."""
    data_dir = Path(data_dir)
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / f"e1_windows_test{int(load_test)}.pt"
    if cache_path.is_file():
        return torch.load(cache_path, weights_only=False)

    manifest_works = []
    splits_data: dict[str, list[tuple[str, Tensor, Tensor, Tensor, Tensor]]] = {
        "train": [],
        "internal_val": [],
        "heldout_test": [],
    }

    for split_name, work_id, author_year, url in CORPUS_SPECS:
        raw_path = raw_dir / f"{work_id}.txt"
        if not raw_path.is_file():
            print(f"Downloading {work_id} ({author_year}) ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "PolarLM-Research/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw_bytes_file = resp.read()
            raw_path.write_bytes(raw_bytes_file)
        else:
            raw_bytes_file = raw_path.read_bytes()

        raw_sha = hashlib.sha256(raw_bytes_file).hexdigest()
        stripped = strip_gutenberg(raw_bytes_file.decode("utf-8", errors="strict"))
        body_bytes = stripped.encode("utf-8")
        body_sha = hashlib.sha256(body_bytes).hexdigest()

        manifest_works.append(
            {
                "split": split_name,
                "work_id": work_id,
                "author_year": author_year,
                "url": url,
                "raw_bytes": len(raw_bytes_file),
                "raw_sha256": raw_sha,
                "body_bytes": len(body_bytes),
                "body_sha256": body_sha,
            }
        )
        if split_name == "heldout_test" and not load_test:
            continue
        inp, tgt, vm, tm = encode_document_windows(body_bytes)
        # Verify exact target accounting: scored targets == len(body_bytes) + 1 (EOS)
        if int(tm.sum().item()) != len(body_bytes) + 1:
            raise RuntimeError(f"target count mismatch on {work_id}")
        splits_data[split_name].append((work_id, inp, tgt, vm, tm))

    def pack(name: str) -> ByteLMSplit:
        items = splits_data[name]
        return ByteLMSplit(
            name=name,
            inputs=torch.cat([x[1] for x in items], dim=0),
            targets=torch.cat([x[2] for x in items], dim=0),
            valid_mask=torch.cat([x[3] for x in items], dim=0),
            target_mask=torch.cat([x[4] for x in items], dim=0),
            work_names=tuple(x[0] for x in items),
            work_window_counts=tuple(len(x[1]) for x in items),
        )

    train_split = pack("train")
    val_split = pack("internal_val")
    test_split = pack("heldout_test") if load_test else None

    # Add-one smoothed unigram baseline on scored train targets (valid target IDs 2..258)
    counts = torch.zeros(VOCAB_SIZE, dtype=torch.float64)
    scored_train = train_split.targets[train_split.target_mask]
    counts.scatter_add_(0, scored_train, torch.ones_like(scored_train, dtype=torch.float64))
    counts[2:] += 1.0  # add-one smoothing over legal targets (EOS + 256 bytes)
    unigram_probs = counts / counts.sum()
    unigram_log_probs = torch.where(counts > 0, unigram_probs.log(), torch.full_like(unigram_probs, -1e9))

    manifest = {
        "version": VERSION,
        "vocab_size": VOCAB_SIZE,
        "window_len": WINDOW_LEN,
        "target_stride": TARGET_STRIDE,
        "works": manifest_works,
        "train_windows": len(train_split.inputs),
        "train_targets": int(train_split.target_mask.sum().item()),
        "val_windows": len(val_split.inputs),
        "val_targets": int(val_split.target_mask.sum().item()),
        "test_windows": len(test_split.inputs) if test_split is not None else None,
        "test_targets": int(test_split.target_mask.sum().item()) if test_split is not None else None,
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    data = E1Data(
        train=train_split,
        internal_val=val_split,
        heldout_test=test_split,
        unigram_log_probs=unigram_log_probs,
        manifest=manifest,
    )
    torch.save(data, cache_path)
    return data


class _CausalControlAttention(nn.Module):
    """Causal anti-shortcut control attention for E1.

    - ``control_mode == 'zero'``: outputs exact zeros (pure per-position byte bigram).
    - ``control_mode == 'uniform'``: causal prefix average ``mean_{j<=i}(V_j)``.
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

    def forward(self, x: Tensor, valid_mask: Tensor, *, causal: bool = True, diagnostics: bool = False):
        if not causal:
            raise ValueError("_CausalControlAttention requires causal=True")
        rate = x.new_zeros(())
        if self.control_mode == "zero":
            return torch.zeros_like(x), rate, None
        _, _, v = self.project(x, valid_mask)  # [T,B,H,L,d_h]
        L = v.shape[-2]
        legal = valid_mask[:, :, None] & valid_mask[:, None, :]
        pos = torch.arange(L, device=v.device)
        legal = legal & (pos[:, None] >= pos)  # [B,L,L]
        denom = legal.sum(dim=-1, keepdim=True).clamp_min(1).to(v.dtype)
        w = (legal.to(v.dtype) / denom)[None, :, None]  # [1,B,1,L,L]
        ctx = (w @ v).masked_fill(~valid_mask[None, :, None, :, None], 0)
        mixed = self.out(ctx.transpose(2, 3).flatten(3)).masked_fill(~valid_mask[None, :, :, None], 0)
        return mixed, rate, None


class _CausalBlock(nn.Module):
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
        elif arm_kind == "zero_attn":
            self.attn = _CausalControlAttention(width, heads, steps, control_mode="zero")
        elif arm_kind == "uniform_causal":
            self.attn = _CausalControlAttention(width, heads, steps, control_mode="uniform")
        else:
            raise ValueError(f"unknown arm_kind: {arm_kind!r}")
        self.ff_norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, ff_width)
        self.fc2 = nn.Linear(ff_width, width)

    def forward(self, spikes: Tensor, mask: Tensor, *, diagnostics: bool = False):
        mixed, rate, stats = self.attn(self.attn_norm(spikes), mask, causal=True, diagnostics=diagnostics)
        x = spikes + mixed
        x = x + self.fc2(F.gelu(self.fc1(self.ff_norm(x))))
        return x.masked_fill(~mask[None, :, :, None], 0), rate, stats


class PolarLM_E1(nn.Module):
    """Causal byte-level LM: binary endpoints + N causal PolarAttn v2/v1/control blocks."""

    def __init__(
        self,
        *,
        arm_kind: str,
        qk_mode: str,
        mapping: str,
        vocab_size: int = VOCAB_SIZE,
        n_layers: int = 2,
        steps: int = 4,
        width: int = 128,
        max_len: int = WINDOW_LEN,
        heads: int = 4,
        ff_width: int = 256,
        embed_mode: str = "binary",
        deep_mode: str = "binary",
    ):
        super().__init__()
        self.arm_kind = arm_kind
        self.qk_mode = qk_mode
        self.mapping = mapping
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.steps = steps
        self.width = width
        self.max_len = max_len
        self.heads = heads
        self.ff_width = ff_width
        self.embed_mode = embed_mode
        self.deep_mode = deep_mode

        self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(max_len, width)
        nn.init.normal_(self.token_embedding.weight, std=1.0)
        # Stronger position init (std=0.5) so local relative offsets survive binary embed quantization.
        nn.init.normal_(self.position_embedding.weight, std=0.5)
        with torch.no_grad():
            self.token_embedding.weight[PAD_ID].zero_()

        self.embed_projection = nn.Linear(width, steps * width)
        _projection_init(self.embed_projection)
        self.embed = HardQuantizer((steps,), embed_mode)

        self.blocks = nn.ModuleList(
            [
                _CausalBlock(width, heads, steps, ff_width, arm_kind=arm_kind, qk_mode=qk_mode, mapping=mapping)
                for _ in range(n_layers)
            ]
        )
        self.deep_projection = nn.Linear(width, width)
        _projection_init(self.deep_projection)
        self.deep = HardQuantizer((steps,), deep_mode)
        self.lm_head = nn.Linear(steps * width, vocab_size)

    def _pad_to_width(self, ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        pad = self.max_len - ids.shape[1]
        if pad < 0:
            raise ValueError(f"sequence length {ids.shape[1]} exceeds max_len={self.max_len}")
        if pad == 0:
            return ids, mask
        return F.pad(ids, (0, pad), value=PAD_ID), F.pad(mask, (0, pad), value=False)

    def _embed_u(self, ids: Tensor, mask: Tensor) -> Tensor:
        safe_ids = ids.masked_fill(~mask, PAD_ID)
        x = self.token_embedding(safe_ids) + self.position_embedding.weight[: ids.shape[1]]
        u = self.embed_projection(x.masked_fill(~mask[:, :, None], 0))
        return u.unflatten(-1, (self.steps, self.width)).permute(2, 0, 1, 3).contiguous()

    def forward(self, ids: Tensor, valid_mask: Tensor, *, details: bool = False):
        orig_len = ids.shape[1]
        ids_p, mask_p = self._pad_to_width(ids, valid_mask)
        check_mask(mask_p, ids_p.shape[0], ids_p.shape[1], ids_p.device)

        emb, ef, estats = self.embed(self._embed_u(ids_p, mask_p), mask_p, diagnostics=details)
        x = emb
        attn_rates = []
        block_stats = []
        for blk in self.blocks:
            x, arate, astats = blk(x, mask_p, diagnostics=details)
            attn_rates.append(arate)
            if details:
                block_stats.append(astats)

        deep, df, dstats = self.deep(self.deep_projection(x), mask_p, diagnostics=details)
        denom = mask_p.sum() * self.width
        erate = (ef.sum(dim=(1, 2, 3)) / denom - 0.20).abs().mean()
        drate = (df.sum(dim=(1, 2, 3)) / denom - 0.20).abs().mean()
        arate_mean = sum(attn_rates) / len(attn_rates)

        # Run lm_head on fixed padded shape before slicing back to orig_len so
        # full-sequence and truncated-prefix forward passes are bit-identical.
        logits = self.lm_head(deep.permute(1, 2, 0, 3).flatten(2))[:, :orig_len, :]
        rate_loss = erate + arate_mean + drate
        if details:
            return logits, rate_loss, {"embed": estats, "blocks": block_stats, "deep": dstats}
        return logits, rate_loss

    @torch.no_grad()
    def calibrate(self, split: ByteLMSplit, *, max_windows: int = CALIB_WINDOWS, batch_size: int = BATCH_SIZE) -> None:
        device = self.token_embedding.weight.device
        n = min(max_windows, len(split.inputs))

        def batches():
            for start in range(0, n, batch_size):
                stop = min(start + batch_size, n)
                yield self._pad_to_width(split.inputs[start:stop].to(device), split.valid_mask[start:stop].to(device))

        embed_vals = torch.cat([_valid_values(self._embed_u(ids, m), m) for ids, m in batches()], dim=-1)
        self.embed.fit_values(embed_vals)
        del embed_vals

        for layer_idx, blk in enumerate(self.blocks):
            if blk.attn.q_quantizer is not None:
                q_vals, k_vals = [], []
                for ids, m in batches():
                    x = self.embed(self._embed_u(ids, m), m)[0]
                    for prev in self.blocks[:layer_idx]:
                        x, _, _ = prev(x, m)
                    uq, uk, _ = blk.attn.project(blk.attn_norm(x), m)
                    q_vals.append(_valid_values(uq, m))
                    k_vals.append(_valid_values(uk, m))
                blk.attn.fit_calibration(torch.cat(q_vals, dim=-1), torch.cat(k_vals, dim=-1))
                del q_vals, k_vals

        deep_vals = []
        for ids, m in batches():
            x = self.embed(self._embed_u(ids, m), m)[0]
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


def build_e1_model(
    arm_kind: str,
    qk_mode: str,
    mapping: str,
    *,
    seed: int,
    n_layers: int = 2,
    embed_mode: str = "binary",
    deep_mode: str = "binary",
) -> PolarLM_E1:
    torch.manual_seed(seed)
    with torch.device("cpu"):
        base = PolarLM_E1(
            arm_kind="v2",
            qk_mode="signed",
            mapping="sinh_cosh",
            n_layers=n_layers,
            embed_mode="binary",
            deep_mode="binary",
        )
    shared = {
        k: v.clone()
        for k, v in base.state_dict().items()
        if "q_quantizer" not in k and "k_quantizer" not in k and not k.endswith(".rho") and not k.endswith(".window")
    }
    with torch.device("cpu"):
        model = PolarLM_E1(
            arm_kind=arm_kind,
            qk_mode=qk_mode,
            mapping=mapping,
            n_layers=n_layers,
            embed_mode=embed_mode,
            deep_mode=deep_mode,
        )
    model.load_state_dict(shared, strict=False)
    return model


@torch.no_grad()
def evaluate_unigram(unigram_log_probs: Tensor, split: ByteLMSplit) -> dict:
    tgts = split.targets[split.target_mask]
    nll_all = float((-unigram_log_probs[tgts]).mean().item())
    body = tgts != EOS_ID
    nll_body = float((-unigram_log_probs[tgts[body]]).mean().item())
    return {
        "nll_all": nll_all,
        "ppl_all": math.exp(nll_all),
        "bpb_all": nll_all / math.log(2.0),
        "nll_body": nll_body,
        "bpb_body": nll_body / math.log(2.0),
        "n_targets": int(tgts.numel()),
    }


@torch.no_grad()
def evaluate_e1(
    model: PolarLM_E1,
    split: ByteLMSplit,
    device: torch.device,
    *,
    collect_details: bool = False,
) -> dict:
    model.eval()
    n_win = len(split.inputs)
    loss_all_sum = 0.0
    cnt_all = 0
    loss_body_sum = 0.0
    cnt_body = 0
    correct_all = 0

    # Context-depth buckets: early (pos 0..31) vs deep left-context (pos 32..63)
    loss_ctx_short = 0.0
    cnt_ctx_short = 0
    loss_ctx_long = 0.0
    cnt_ctx_long = 0

    q_ev = q_den = k_ev = k_den = q_pos = q_neg = 0.0
    e_ev = e_den = e_pos = e_neg = d_ev = d_den = d_pos = d_neg = 0.0
    l1_sum = cancel_sum = rows_sum = 0.0
    cos_mv_sum = 0.0
    cos_mv_cnt = 0

    for start in range(0, n_win, BATCH_SIZE):
        stop = min(start + BATCH_SIZE, n_win)
        inp = split.inputs[start:stop].to(device)
        tgt = split.targets[start:stop].to(device)
        vm = split.valid_mask[start:stop].to(device)
        tm = split.target_mask[start:stop].to(device)

        if collect_details:
            logits, _, stats = model(inp, vm, details=True)
        else:
            logits, _ = model(inp, vm)
            stats = None

        # Per-position CE loss [B, L]
        ce_pos = F.cross_entropy(logits.reshape(-1, model.vocab_size), tgt.reshape(-1), reduction="none").reshape_as(tgt)
        scored_loss = ce_pos[tm].double()
        loss_all_sum += float(scored_loss.sum().item())
        cnt_all += int(tm.sum().item())
        preds = logits.argmax(dim=-1)
        correct_all += int((preds[tm] == tgt[tm]).sum().item())

        body_mask = tm & (tgt != EOS_ID)
        loss_body_sum += float(ce_pos[body_mask].double().sum().item())
        cnt_body += int(body_mask.sum().item())

        # Position buckets along L=64
        short_m = tm[:, :32]
        long_m = tm[:, 32:]
        if short_m.any().item():
            loss_ctx_short += float(ce_pos[:, :32][short_m].double().sum().item())
            cnt_ctx_short += int(short_m.sum().item())
        if long_m.any().item():
            loss_ctx_long += float(ce_pos[:, 32:][long_m].double().sum().item())
            cnt_ctx_long += int(long_m.sum().item())

        if stats is not None:
            e_ev += float(stats["embed"]["event"].sum().item())
            e_den += float(stats["embed"]["denominator"].sum().item())
            e_pos += float(stats["embed"]["pos"].sum().item())
            e_neg += float(stats["embed"]["neg"].sum().item())
            d_ev += float(stats["deep"]["event"].sum().item())
            d_den += float(stats["deep"]["denominator"].sum().item())
            d_pos += float(stats["deep"]["pos"].sum().item())
            d_neg += float(stats["deep"]["neg"].sum().item())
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
                # Causal prefix mean(V) vs context cosine
                v_t = astats["v"].double()
                ctx_t = astats["context"].double()
                L = v_t.shape[-2]
                legal = vm[:, :, None] & vm[:, None, :]
                pos = torch.arange(L, device=device)
                legal = legal & (pos[:, None] >= pos)
                w_uni = (legal.double() / legal.sum(dim=-1, keepdim=True).clamp_min(1).double())[None, :, None]
                mean_v = w_uni @ v_t
                dot_vc = (mean_v * ctx_t).sum(dim=-1)
                nv, nc = mean_v.norm(dim=-1), ctx_t.norm(dim=-1)
                valid_4d = vm[None, :, None, :].expand_as(dot_vc) & (nv > 1e-12) & (nc > 1e-12)
                if valid_4d.any().item():
                    cos_mv_sum += float((dot_vc[valid_4d] / (nv[valid_4d] * nc[valid_4d])).sum().item())
                    cos_mv_cnt += int(valid_4d.sum().item())

    nll_all = loss_all_sum / max(cnt_all, 1)
    nll_body = loss_body_sum / max(cnt_body, 1)
    out = {
        "nll_all": nll_all,
        "ppl_all": math.exp(nll_all),
        "bpb_all": nll_all / math.log(2.0),
        "nll_body": nll_body,
        "bpb_body": nll_body / math.log(2.0),
        "acc_all": correct_all / max(cnt_all, 1),
        "n_targets": cnt_all,
        "n_body": cnt_body,
        "nll_ctx_short": loss_ctx_short / max(cnt_ctx_short, 1) if cnt_ctx_short else float("nan"),
        "nll_ctx_long": loss_ctx_long / max(cnt_ctx_long, 1) if cnt_ctx_long else float("nan"),
    }
    if collect_details:
        lam_layers = []
        for blk in model.blocks:
            dl = getattr(blk.attn, "diff_logit", None)
            if dl is not None:
                lam_layers.append(torch.sigmoid(dl.detach()).cpu().tolist())
        out.update(
            {
                "embed_rate": e_ev / max(e_den, 1.0),
                "embed_neg_share": (e_neg / max(e_pos + e_neg, 1.0)) if model.embed_mode == "signed" else 0.0,
                "deep_rate": d_ev / max(d_den, 1.0),
                "deep_neg_share": (d_neg / max(d_pos + d_neg, 1.0)) if model.deep_mode == "signed" else 0.0,
                "q_rate": (q_ev / q_den) if q_den > 0 else None,
                "k_rate": (k_ev / k_den) if k_den > 0 else None,
                "q_neg_share": (q_neg / max(q_pos + q_neg, 1.0)) if q_den > 0 else None,
                "l1_mean": (l1_sum / rows_sum) if rows_sum > 0 else None,
                "cancel_mean": (cancel_sum / rows_sum) if rows_sum > 0 else None,
                "cos_meanv_ctx": (cos_mv_sum / cos_mv_cnt) if cos_mv_cnt > 0 else None,
                "diff_lambda": lam_layers if lam_layers else None,
            }
        )
    return out


def _lr_multiplier(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def train_and_eval_e1(
    data: E1Data,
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
    eval_test: bool,
    embed_mode: str = "binary",
    deep_mode: str = "binary",
) -> dict:
    t0 = time.monotonic()
    model = build_e1_model(
        arm_kind, qk_mode, mapping, seed=seed, n_layers=n_layers, embed_mode=embed_mode, deep_mode=deep_mode
    ).to(device)
    model.eval()
    model.calibrate(data.train, max_windows=CALIB_WINDOWS, batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.optimizer_groups(), lr=lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda st: _lr_multiplier(st, WARMUP_STEPS, max_steps, 0.1)
    )

    tr = data.train
    n_win = len(tr.inputs)
    best_val_nll = float("inf")
    best_step = 0
    best_state = None
    history = []

    step = 0
    epoch = 0
    model.train()
    while step < max_steps:
        epoch += 1
        g = torch.Generator().manual_seed(seed * 10000 + epoch)
        perm = torch.randperm(n_win, generator=g)
        for start in range(0, n_win, BATCH_SIZE):
            if step >= max_steps:
                break
            idx = perm[start : start + BATCH_SIZE]
            if len(idx) < 2:
                continue
            inp = tr.inputs[idx].to(device)
            tgt = tr.targets[idx].to(device)
            vm = tr.valid_mask[idx].to(device)
            tm = tr.target_mask[idx].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, rate_loss = model(inp, vm)
            ce_pos = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="none").reshape_as(tgt)
            ce = ce_pos[tm].mean()
            loss = ce + REGULARIZER * rate_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % eval_every == 0 or step == max_steps:
                val_m = evaluate_e1(model, data.internal_val, device, collect_details=False)
                history.append(
                    {
                        "step": step,
                        "val_nll": val_m["nll_all"],
                        "val_bpb": val_m["bpb_all"],
                        "val_ppl": val_m["ppl_all"],
                        "val_acc": val_m["acc_all"],
                    }
                )
                if val_m["nll_all"] < best_val_nll:
                    best_val_nll = val_m["nll_all"]
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.train()

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_final = evaluate_e1(model, data.internal_val, device, collect_details=True)
    test_final = (
        evaluate_e1(model, data.heldout_test, device, collect_details=True)
        if (eval_test and data.heldout_test is not None)
        else None
    )
    return {
        "arm": arm_label,
        "arm_kind": arm_kind,
        "embed_mode": embed_mode,
        "qk_mode": qk_mode,
        "deep_mode": deep_mode,
        "mapping": mapping,
        "seed": seed,
        "n_layers": n_layers,
        "max_steps": max_steps,
        "best_step": best_step,
        "elapsed_seconds": time.monotonic() - t0,
        "internal_val": val_final,
        "heldout_test": test_final,
        "history": history,
    }


PILOT_ARMS = (
    ("ctrl:zero_attn", "zero_attn", "continuous", "softmax"),
    ("ctrl:uniform_causal", "uniform_causal", "continuous", "softmax"),
    ("v2:C×softmax", "v2", "continuous", "softmax"),
    ("v2:S×sinh_cosh", "v2", "signed", "sinh_cosh"),
    ("v2:M×sinh_cosh", "v2", "magnitude", "sinh_cosh"),
    ("v2:B×sinh_cosh", "v2", "binary", "sinh_cosh"),
    ("v2:S×softmax", "v2", "signed", "softmax"),
    ("v2:M×softmax", "v2", "magnitude", "softmax"),
    ("v2:B×softmax", "v2", "binary", "softmax"),
    ("v2:S×exp2_pow2_t", "v2", "signed", "exp2_pow2_t"),
    ("v2:S×sinh_cosh_pow2_t", "v2", "signed", "sinh_cosh_pow2_t"),
    ("v2:S×sinh_cosh_intshift", "v2", "signed", "sinh_cosh_intshift"),
    ("v1:S×pow2_l1", "v1", "signed", "pow2_l1"),
)


CORE6_ARMS = (
    ("v2:C×softmax", "v2", "continuous", "softmax"),
    ("v2:S×softmax", "v2", "signed", "softmax"),
    ("v2:B×softmax", "v2", "binary", "softmax"),
    ("v2:M×softmax", "v2", "magnitude", "softmax"),
    ("v2:S×exp2_pow2_t", "v2", "signed", "exp2_pow2_t"),
    ("v2:B×exp2_pow2_t", "v2", "binary", "exp2_pow2_t"),
)


SF4_ARMS = (
    ("v2:S×exp2_intshift", "v2", "signed", "exp2_intshift"),
    ("v2:S×polar_diff_pow2_t", "v2", "signed", "polar_diff_pow2_t"),
    ("v2:S×polar_diff_intshift", "v2", "signed", "polar_diff_intshift"),
    ("v2:S×coact_polar_intshift", "v2", "signed", "coact_polar_intshift"),
)


INTSHIFT3_ARMS = (
    ("v2:S×exp2_intshift", "v2", "signed", "exp2_intshift"),
    ("v2:B×exp2_intshift", "v2", "binary", "exp2_intshift"),
    ("v2:M×exp2_intshift", "v2", "magnitude", "exp2_intshift"),
)

# Full 2x2x2 Polarity Placement Matrix (E x A x D in {B, S}^3) on finalized softmax-free exp2_intshift.
# Tuple layout: (label, arm_kind, qk_mode, mapping, embed_mode, deep_mode)
PLACE8_ARMS = (
    ("place:BBB", "v2", "binary", "exp2_intshift", "binary", "binary"),
    ("place:SBB", "v2", "binary", "exp2_intshift", "signed", "binary"),
    ("place:BSB", "v2", "signed", "exp2_intshift", "binary", "binary"),
    ("place:BBS", "v2", "binary", "exp2_intshift", "binary", "signed"),
    ("place:SSB", "v2", "signed", "exp2_intshift", "signed", "binary"),
    ("place:SBS", "v2", "binary", "exp2_intshift", "signed", "signed"),
    ("place:BSS", "v2", "signed", "exp2_intshift", "binary", "signed"),
    ("place:SSS", "v2", "signed", "exp2_intshift", "signed", "signed"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="E1 Byte-level Causal LM for PolarAttn v2")
    parser.add_argument("--data-dir", type=Path, default=Path("PolarAttention/data/e1_gutenberg"))
    parser.add_argument("--out-dir", type=Path, default=Path("PolarAttention/results/pa-e1-v2"))
    parser.add_argument("--arm-set", choices=("pilot", "core6", "sf4", "intshift3", "place8"), default="pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()

    device = runner.configure_device(args.device)
    if device.type == "cuda":
        _ = torch.zeros(1, device=device)

    data = prepare_corpus(args.data_dir, load_test=args.eval_test)
    uni_val = evaluate_unigram(data.unigram_log_probs, data.internal_val)
    uni_test = evaluate_unigram(data.unigram_log_probs, data.heldout_test) if (args.eval_test and data.heldout_test is not None) else None
    print(
        f"Prepared E1 corpus: train={data.manifest['train_targets']:,} targets ({data.manifest['train_windows']:,} win) | "
        f"val={data.manifest['val_targets']:,} targets ({data.manifest['val_windows']:,} win) | "
        f"unigram val NLL={uni_val['nll_all']:.4f} (bpb={uni_val['bpb_all']:.4f}, PPL={uni_val['ppl_all']:.2f})",
        flush=True,
    )
    if uni_test is not None:
        print(
            f"Sealed heldout_test: {data.manifest['test_targets']:,} targets ({data.manifest['test_windows']:,} win) | "
            f"unigram test NLL={uni_test['nll_all']:.4f} (bpb={uni_test['bpb_all']:.4f}, PPL={uni_test['ppl_all']:.2f})",
            flush=True,
        )

    arms_map = {
        "pilot": PILOT_ARMS,
        "core6": CORE6_ARMS,
        "sf4": SF4_ARMS,
        "intshift3": INTSHIFT3_ARMS,
        "place8": PLACE8_ARMS,
    }
    arms = arms_map[args.arm_set]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    units_dir = args.out_dir / f"units_{args.arm_set}_L{args.n_layers}_s{args.max_steps}"
    units_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    per_arm: dict[str, list[dict]] = {a[0]: [] for a in arms}
    for seed in args.seeds:
        print(f"\n=== E1 Byte-LM ({args.arm_set}) | Seed {seed} | layers={args.n_layers} | steps={args.max_steps} ===", flush=True)
        for spec in arms:
            if len(spec) == 6:
                label, kind, qk_mode, mapping, embed_mode, deep_mode = spec
            else:
                label, kind, qk_mode, mapping = spec
                embed_mode, deep_mode = "binary", "binary"
            safe_arm = label.replace(":", "_").replace("×", "x")
            unit_path = units_dir / f"{safe_arm}__seed{seed}.json"
            if unit_path.is_file():
                res = json.loads(unit_path.read_text(encoding="utf-8"))
                cached = " [cached]"
            else:
                res = train_and_eval_e1(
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
                    eval_test=args.eval_test,
                    embed_mode=embed_mode,
                    deep_mode=deep_mode,
                )
                tmp = unit_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                tmp.replace(unit_path)
                cached = ""
            per_arm[label].append(res)
            iv = res["internal_val"]
            qr = f"{iv['q_rate']:.3f}" if iv["q_rate"] is not None else " NA  "
            cmv = f"{iv['cos_meanv_ctx']:+.3f}" if iv["cos_meanv_ctx"] is not None else "  NA  "
            tst = f" | test_nll={res['heldout_test']['nll_all']:.4f}" if res["heldout_test"] is not None else ""
            print(
                f"  {label:24s} | nll={iv['nll_all']:.4f} (bpb={iv['bpb_all']:.3f}, ppl={iv['ppl_all']:5.2f}) | "
                f"acc={iv['acc_all']*100:5.2f}% (st {res['best_step']:4d}) | "
                f"q_r={qr} | cos={cmv}{tst} | {res['elapsed_seconds']:.1f}s{cached}",
                flush=True,
            )

    out_path = args.out_dir / f"summary_{args.arm_set}_L{args.n_layers}_s{args.max_steps}_seeds{''.join(map(str, args.seeds))}.json"
    payload = {
        "version": VERSION,
        "arm_set": args.arm_set,
        "n_layers": args.n_layers,
        "max_steps": args.max_steps,
        "eval_every": args.eval_every,
        "lr": args.lr,
        "warmup_steps": WARMUP_STEPS,
        "seeds": list(args.seeds),
        "eval_test": args.eval_test,
        "device": runner.device_record(device),
        "unigram_val": uni_val,
        "unigram_test": uni_test,
        "manifest_summary": {
            "train_targets": data.manifest["train_targets"],
            "val_targets": data.manifest["val_targets"],
            "test_targets": data.manifest["test_targets"],
            "n_works": len(data.manifest["works"]),
        },
        "elapsed_seconds": time.monotonic() - t0,
        "per_arm": per_arm,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved E1 summary to {out_path} ({payload['elapsed_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
