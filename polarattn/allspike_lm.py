"""Route 1: True All-Spiking, Softmax-Free, GELU-Free Causal Byte LM.

Standalone module built to test whether eliminating the continuous FP32
backbone highway (continuous V, residual GELU FFN, continuous deep_proj) opens
up large, mechanistically readable binary vs signed separation across sites:
  - E : input embedding spike (and block-entry spike for l>=1 via in_mode)
  - A : attention Q/K spikes feeding pure integer bit-shift ``exp2_intshift``
  - V : attention Value spikes (no continuous V!)
  - F : spike-driven FFN (``ffn_in_q -> fc1 -> ffn_mid_q -> fc2``, ZERO GELU!)
  - D : deep readout spike directly feeding ``lm_head``

Does not modify any frozen v1 files or existing e1_lm.py results.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import check_mask
from .attention_v2 import UnitRMSQuantizer, qk_rmsnorm, weight_rows_v2
from .e1_lm import (
    BATCH_SIZE,
    BOS_ID,
    CALIB_WINDOWS,
    PAD_ID,
    VOCAB_SIZE,
    WINDOW_LEN,
    ByteLMSplit,
    E1Data,
    prepare_corpus,
)

DEFAULT_DATA_DIR = Path("PolarAttention/data/e1_gutenberg")

VERSION = "pa-allspike-route1-v2"
_HARD_MODES = ("binary", "magnitude", "signed")
_RMS_EPS = 1e-6
_RATE_TARGET = 0.20


def stdnorm_4d(u: Tensor, valid_mask: Tensor, *, eps: float = _RMS_EPS) -> Tensor:
    """Parameter-free zero-mean, unit-std normalization along the last axis for [T,B,L,C].

    Removes any positive DC offset accumulated in the residual stream from upstream
    unsigned {0,+1} spikes so downstream symmetric signed quantizers never collapse.
    """
    if u.ndim != 4 or u.dtype not in (torch.float32, torch.float64):
        raise ValueError("u must be FP32 or FP64 [T,B,L,C]")
    check_mask(valid_mask, u.shape[1], u.shape[2], u.device)
    invalid = ~valid_mask[None, :, :, None]
    masked = u.masked_fill(invalid, 0)
    centered = (masked - masked.mean(dim=-1, keepdim=True)).masked_fill(invalid, 0)
    inv_std = torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + eps)
    return (centered * inv_std).masked_fill(invalid, 0)


def _code_audit(codes: Tensor, valid_mask: Tensor) -> dict[str, float]:
    """Compute exact emitted firing rate and emitted negative-code share."""
    with torch.no_grad():
        if codes.ndim == 4:
            # [T, B, L, C]
            valid = valid_mask[None, :, :, None].expand_as(codes)
        elif codes.ndim == 5:
            # [T, B, H, L, d_h]
            valid = valid_mask[None, :, None, :, None].expand_as(codes)
        else:
            raise ValueError(f"unexpected codes ndim: {codes.ndim}")
        active = (codes != 0) & valid
        neg = (codes < 0) & valid
        ev = float(active.sum().item())
        ng = float(neg.sum().item())
        den = float(valid.sum().item())
        return {"events": ev, "neg": ng, "denom": den}


def _rate_loss_4d(events: Tensor, valid_mask: Tensor, target: float = _RATE_TARGET) -> Tensor:
    denom = valid_mask.sum() * events.shape[-1]
    rate = events.sum(dim=(1, 2, 3)) / denom
    return (rate - target).abs().mean()


def _rate_loss_5d(events: Tensor, valid_mask: Tensor, target: float = _RATE_TARGET) -> Tensor:
    denom = valid_mask.sum() * events.shape[-1]
    rate = events.sum(dim=(1, 3, 4)) / denom
    return (rate - target).abs().mean()


class _ContinuousCausalBlock(nn.Module):
    """Standard continuous Pre-LN Transformer block (softmax + continuous V + GELU)."""

    def __init__(self, width: int, heads: int, steps: int, ff_width: int):
        super().__init__()
        self.width = width
        self.heads = heads
        self.steps = steps
        self.head_width = width // heads
        self.scale = math.sqrt(self.head_width)
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, ff_width)
        self.fc2 = nn.Linear(ff_width, width)

    def forward(self, x: Tensor, valid_mask: Tensor, *, diagnostics: bool = False):
        invalid = ~valid_mask[None, :, :, None]
        h = self.attn_norm(x).masked_fill(invalid, 0)
        proj = self.qkv(h).masked_fill(invalid, 0)
        q, k, v = proj.unflatten(-1, (3, self.heads, self.head_width)).permute(3, 0, 1, 4, 2, 5)
        length = x.shape[2]
        pos = torch.arange(length, device=x.device)
        legal = (valid_mask[:, :, None] & valid_mask[:, None, :]) & (pos[:, None] >= pos)
        legal_b = legal[None, :, None]
        scores = ((q @ k.transpose(-2, -1)) / self.scale).masked_fill(~legal_b, 0)
        weights = weight_rows_v2(scores, legal_b, "softmax")
        ctx = (weights @ v).masked_fill(~legal_b.any(dim=-1, keepdim=True), 0)
        mixed = self.out(ctx.transpose(2, 3).flatten(3)).masked_fill(invalid, 0)
        x = (x + mixed).masked_fill(invalid, 0)
        ff = self.fc2(F.gelu(self.fc1(self.ff_norm(x).masked_fill(invalid, 0)))).masked_fill(invalid, 0)
        x = (x + ff).masked_fill(invalid, 0)
        return x, x.new_zeros(()), ({} if diagnostics else None)


class AllSpikeCausalAttention(nn.Module):
    """100% spike-driven causal attention: Q, K, V all quantized; pure integer shift weights."""

    def __init__(
        self,
        width: int,
        heads: int,
        steps: int,
        *,
        qk_mode: str,
        v_mode: str,
        mapping: str = "exp2_intshift",
    ):
        super().__init__()
        if qk_mode not in _HARD_MODES or v_mode not in _HARD_MODES:
            raise ValueError(f"modes must be in {_HARD_MODES}, got qk={qk_mode!r}, v={v_mode!r}")
        if mapping not in ("exp2_intshift", "softmax"):
            raise ValueError(f"unsupported mapping for AllSpikeCausalAttention: {mapping!r}")
        self.width = width
        self.heads = heads
        self.steps = steps
        self.head_width = width // heads
        self.qk_mode = qk_mode
        self.v_mode = v_mode
        self.mapping = mapping

        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.q_quant = UnitRMSQuantizer((steps, heads), qk_mode)
        self.k_quant = UnitRMSQuantizer((steps, heads), qk_mode)
        self.v_quant = UnitRMSQuantizer((steps, heads), v_mode)

    def project_pre(self, s_in: Tensor, valid_mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        invalid = ~valid_mask[None, :, :, None]
        proj = self.qkv(s_in.masked_fill(invalid, 0)).masked_fill(invalid, 0)
        u_q, u_k, u_v = proj.unflatten(-1, (3, self.heads, self.head_width)).permute(3, 0, 1, 4, 2, 5)
        return (
            qk_rmsnorm(u_q, valid_mask),
            qk_rmsnorm(u_k, valid_mask),
            qk_rmsnorm(u_v, valid_mask),
        )

    def forward(self, s_in: Tensor, valid_mask: Tensor, *, diagnostics: bool = False):
        invalid = ~valid_mask[None, :, :, None]
        u_q_hat, u_k_hat, u_v_hat = self.project_pre(s_in, valid_mask)
        q, q_ev, _ = self.q_quant(u_q_hat, valid_mask, diagnostics=False)
        k, k_ev, _ = self.k_quant(u_k_hat, valid_mask, diagnostics=False)
        v, v_ev, _ = self.v_quant(u_v_hat, valid_mask, diagnostics=False)

        length = s_in.shape[2]
        pos = torch.arange(length, device=s_in.device)
        legal = (valid_mask[:, :, None] & valid_mask[:, None, :]) & (pos[:, None] >= pos)
        legal_b = legal[None, :, None]

        raw_scores = (q @ k.transpose(-2, -1)).masked_fill(~legal_b, 0)
        if self.mapping == "exp2_intshift":
            scaled = raw_scores
        else:
            scaled = (raw_scores / (_RATE_TARGET * math.sqrt(self.head_width))).masked_fill(~legal_b, 0)
        weights = weight_rows_v2(scaled, legal_b, self.mapping)
        ctx = (weights @ v).masked_fill(~legal_b.any(dim=-1, keepdim=True), 0)
        mixed = self.out(ctx.transpose(2, 3).flatten(3)).masked_fill(invalid, 0)

        rate_loss = (
            _rate_loss_5d(q_ev, valid_mask) + _rate_loss_5d(k_ev, valid_mask) + _rate_loss_5d(v_ev, valid_mask)
        )

        stats = None
        if diagnostics:
            stats = {
                "q": _code_audit(q, valid_mask),
                "k": _code_audit(k, valid_mask),
                "v": _code_audit(v, valid_mask),
                "q_codes": q.detach(),
                "k_codes": k.detach(),
                "v_codes": v.detach(),
            }
        return mixed, rate_loss, stats


class AllSpikeCausalBlock(nn.Module):
    """100% spike-driven MS-Shortcut block: zero softmax, zero GELU, zero continuous V/FFN."""

    def __init__(
        self,
        width: int,
        heads: int,
        steps: int,
        ff_width: int,
        *,
        is_first: bool,
        in_mode: str,
        qk_mode: str,
        v_mode: str,
        ffn_mode: str,
        mapping: str = "exp2_intshift",
    ):
        super().__init__()
        if in_mode not in _HARD_MODES or ffn_mode not in _HARD_MODES:
            raise ValueError(f"modes must be in {_HARD_MODES}")
        self.is_first = is_first
        self.in_quant = None if is_first else UnitRMSQuantizer((steps,), in_mode)
        self.attn = AllSpikeCausalAttention(
            width, heads, steps, qk_mode=qk_mode, v_mode=v_mode, mapping=mapping
        )
        self.ffn_in_quant = UnitRMSQuantizer((steps,), ffn_mode)
        self.fc1 = nn.Linear(width, ff_width)
        self.ffn_mid_quant = UnitRMSQuantizer((steps,), ffn_mode)
        self.fc2 = nn.Linear(ff_width, width)

    def forward(
        self,
        x: Tensor,
        valid_mask: Tensor,
        *,
        s_in_override: Tensor | None = None,
        diagnostics: bool = False,
    ):
        invalid = ~valid_mask[None, :, :, None]
        rate_terms = []
        audit: dict[str, dict[str, float]] | None = {} if diagnostics else None

        if self.in_quant is None:
            # Block 0 directly receives hard spikes S_E from embed_quant.
            s_in = (x if s_in_override is None else s_in_override).masked_fill(invalid, 0)
        else:
            s_in, in_ev, _ = self.in_quant(stdnorm_4d(x, valid_mask), valid_mask, diagnostics=False)
            rate_terms.append(_rate_loss_4d(in_ev, valid_mask))
            if audit is not None:
                audit["in"] = _code_audit(s_in, valid_mask)

        mixed, attn_rl, attn_st = self.attn(s_in, valid_mask, diagnostics=diagnostics)
        rate_terms.append(attn_rl)
        if audit is not None and attn_st is not None:
            audit["q"] = attn_st["q"]
            audit["k"] = attn_st["k"]
            audit["v"] = attn_st["v"]

        x = (x + mixed).masked_fill(invalid, 0)

        # GELU-free spike-driven FFN
        s_f1, f1_ev, _ = self.ffn_in_quant(stdnorm_4d(x, valid_mask), valid_mask, diagnostics=False)
        h_ff = self.fc1(s_f1).masked_fill(invalid, 0)
        s_f2, f2_ev, _ = self.ffn_mid_quant(stdnorm_4d(h_ff, valid_mask), valid_mask, diagnostics=False)
        ff_out = self.fc2(s_f2).masked_fill(invalid, 0)
        x = (x + ff_out).masked_fill(invalid, 0)

        rate_terms.append(_rate_loss_4d(f1_ev, valid_mask))
        rate_terms.append(_rate_loss_4d(f2_ev, valid_mask))
        if audit is not None:
            audit["f1"] = _code_audit(s_f1, valid_mask)
            audit["f2"] = _code_audit(s_f2, valid_mask)

        rate_loss = sum(rate_terms)
        return x, rate_loss, audit


class AllSpikeLM(nn.Module):
    """All-Spiking Causal Byte LM (or matched continuous GELU+softmax reference)."""

    def __init__(
        self,
        *,
        continuous_ref: bool = False,
        embed_mode: str = "binary",
        in_mode: str = "binary",
        qk_mode: str = "binary",
        v_mode: str = "binary",
        ffn_mode: str = "binary",
        deep_mode: str = "binary",
        mapping: str = "exp2_intshift",
        vocab_size: int = VOCAB_SIZE,
        n_layers: int = 2,
        steps: int = 1,
        width: int = 128,
        max_len: int = WINDOW_LEN,
        heads: int = 4,
        ff_width: int = 256,
    ):
        super().__init__()
        self.continuous_ref = continuous_ref
        self.embed_mode = embed_mode
        self.in_mode = in_mode
        self.qk_mode = qk_mode
        self.v_mode = v_mode
        self.ffn_mode = ffn_mode
        self.deep_mode = deep_mode
        self.mapping = mapping
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.steps = steps
        self.width = width
        self.max_len = max_len
        self.heads = heads
        self.ff_width = ff_width

        self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(max_len, width)
        nn.init.normal_(self.token_embedding.weight, std=1.0)
        nn.init.normal_(self.position_embedding.weight, std=0.5)
        with torch.no_grad():
            self.token_embedding.weight[PAD_ID].zero_()

        self.embed_projection = nn.Linear(width, steps * width)
        nn.init.normal_(self.embed_projection.weight, std=1.0 / math.sqrt(width))
        nn.init.zeros_(self.embed_projection.bias)

        if continuous_ref:
            self.embed_quant = None
            self.embed_out = None
            self.blocks = nn.ModuleList(
                [_ContinuousCausalBlock(width, heads, steps, ff_width) for _ in range(n_layers)]
            )
            self.deep_norm = nn.LayerNorm(width)
            self.deep_quant = None
        else:
            self.embed_quant = UnitRMSQuantizer((steps,), embed_mode)
            # Synaptic write from hard input spikes S_E into residual membrane X_0:
            # zero continuous bypass of E, while CLT ensures X_0 is symmetric Gaussian
            # rather than right-skewed Bernoulli(0.2).
            self.embed_out = nn.Linear(width, width)
            self.blocks = nn.ModuleList(
                [
                    AllSpikeCausalBlock(
                        width,
                        heads,
                        steps,
                        ff_width,
                        is_first=(idx == 0),
                        in_mode=in_mode,
                        qk_mode=qk_mode,
                        v_mode=v_mode,
                        ffn_mode=ffn_mode,
                        mapping=mapping,
                    )
                    for idx in range(n_layers)
                ]
            )
            self.deep_norm = None
            self.deep_quant = UnitRMSQuantizer((steps,), deep_mode)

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
        invalid = ~mask_p[None, :, :, None]

        u_emb = self._embed_u(ids_p, mask_p)
        rate_terms = []
        audit_blocks = []
        audit_embed = None
        audit_deep = None

        if self.continuous_ref:
            x = u_emb.masked_fill(invalid, 0)
            for blk in self.blocks:
                x, _, _ = blk(x, mask_p, diagnostics=False)
            deep = self.deep_norm(x).masked_fill(invalid, 0)
            rate_loss = x.new_zeros(())
        else:
            assert self.embed_quant is not None and self.embed_out is not None and self.deep_quant is not None
            s_e, e_ev, _ = self.embed_quant(stdnorm_4d(u_emb, mask_p), mask_p, diagnostics=False)
            rate_terms.append(_rate_loss_4d(e_ev, mask_p))
            if details:
                audit_embed = _code_audit(s_e, mask_p)

            x = self.embed_out(s_e).masked_fill(invalid, 0)
            for idx, blk in enumerate(self.blocks):
                x, brl, bst = blk(x, mask_p, s_in_override=(s_e if idx == 0 else None), diagnostics=details)
                rate_terms.append(brl)
                if details:
                    audit_blocks.append(bst)

            deep, d_ev, _ = self.deep_quant(stdnorm_4d(x, mask_p), mask_p, diagnostics=False)
            rate_terms.append(_rate_loss_4d(d_ev, mask_p))
            if details:
                audit_deep = _code_audit(deep, mask_p)
            rate_loss = sum(rate_terms)

        # Fixed padded shape before slicing preserves bit-identical truncated-prefix equivalence
        logits = self.lm_head(deep.permute(1, 2, 0, 3).flatten(2))[:, :orig_len, :]
        if details:
            return logits, rate_loss, {"embed": audit_embed, "blocks": audit_blocks, "deep": audit_deep}
        return logits, rate_loss

    @torch.no_grad()
    def calibrate(self, split: ByteLMSplit, *, max_windows: int = CALIB_WINDOWS, batch_size: int = BATCH_SIZE) -> None:
        """Sequentially calibrate every UnitRMSQuantizer to exact 0.80 quantile on train split."""
        if self.continuous_ref:
            return
        self.eval()
        device = self.token_embedding.weight.device
        n_cal = min(len(split.inputs), max_windows)

        def pack_4d(chunks: list[Tensor]) -> Tensor:
            # each [T, N_i]
            return torch.cat(chunks, dim=1).cpu()

        def pack_5d(chunks: list[Tensor]) -> Tensor:
            # each [T, H, N_i]
            return torch.cat(chunks, dim=2).cpu()

        def collect_4d(t: Tensor, mask_p: Tensor) -> Tensor:
            # t: [T, B, L, C] -> [T, N_valid * C]
            return t[:, mask_p, :].flatten(1).cpu()

        def collect_5d(t: Tensor, mask_p: Tensor) -> Tensor:
            # t: [T, B, H, L, d_h] -> [T, H, N_valid * d_h]
            return t.permute(0, 2, 1, 3, 4)[:, :, mask_p, :].flatten(2).cpu()

        def iter_batches():
            for s in range(0, n_cal, batch_size):
                e = min(s + batch_size, n_cal)
                ids_p, mask_p = self._pad_to_width(split.inputs[s:e].to(device), split.valid_mask[s:e].to(device))
                yield ids_p, mask_p

        # 1. Calibrate embed_quant
        assert self.embed_quant is not None and self.deep_quant is not None
        emb_vals = []
        for ids_p, mask_p in iter_batches():
            u_emb = stdnorm_4d(self._embed_u(ids_p, mask_p), mask_p)
            emb_vals.append(collect_4d(u_emb, mask_p))
        self.embed_quant.fit_values(pack_4d(emb_vals))

        # 2. Layer-by-layer calibration
        for b_idx, blk in enumerate(self.blocks):
            assert isinstance(blk, AllSpikeCausalBlock)
            # 2a. in_quant (if l >= 1)
            if blk.in_quant is not None:
                in_vals = []
                for ids_p, mask_p in iter_batches():
                    x, _ = self._run_prefix_to_block(ids_p, mask_p, b_idx)
                    in_vals.append(collect_4d(stdnorm_4d(x, mask_p), mask_p))
                blk.in_quant.fit_values(pack_4d(in_vals))

            # 2b. Q, K, V quantizers
            qv, kv, vv = [], [], []
            for ids_p, mask_p in iter_batches():
                x, s_e = self._run_prefix_to_block(ids_p, mask_p, b_idx)
                s_in = s_e if blk.in_quant is None else blk.in_quant(stdnorm_4d(x, mask_p), mask_p)[0]
                uq, uk, uv = blk.attn.project_pre(s_in, mask_p)
                qv.append(collect_5d(uq, mask_p))
                kv.append(collect_5d(uk, mask_p))
                vv.append(collect_5d(uv, mask_p))
            blk.attn.q_quant.fit_values(pack_5d(qv))
            blk.attn.k_quant.fit_values(pack_5d(kv))
            blk.attn.v_quant.fit_values(pack_5d(vv))

            # 2c. ffn_in_quant
            f1_vals = []
            for ids_p, mask_p in iter_batches():
                x, s_e = self._run_prefix_to_block(ids_p, mask_p, b_idx)
                s_in = s_e if blk.in_quant is None else blk.in_quant(stdnorm_4d(x, mask_p), mask_p)[0]
                mixed, _, _ = blk.attn(s_in, mask_p)
                x_mid = (x + mixed).masked_fill(~mask_p[None, :, :, None], 0)
                f1_vals.append(collect_4d(stdnorm_4d(x_mid, mask_p), mask_p))
            blk.ffn_in_quant.fit_values(pack_4d(f1_vals))

            # 2d. ffn_mid_quant (replaces GELU)
            f2_vals = []
            for ids_p, mask_p in iter_batches():
                x, s_e = self._run_prefix_to_block(ids_p, mask_p, b_idx)
                s_in = s_e if blk.in_quant is None else blk.in_quant(stdnorm_4d(x, mask_p), mask_p)[0]
                mixed, _, _ = blk.attn(s_in, mask_p)
                x_mid = (x + mixed).masked_fill(~mask_p[None, :, :, None], 0)
                s_f1 = blk.ffn_in_quant(stdnorm_4d(x_mid, mask_p), mask_p)[0]
                h_ff = blk.fc1(s_f1).masked_fill(~mask_p[None, :, :, None], 0)
                f2_vals.append(collect_4d(stdnorm_4d(h_ff, mask_p), mask_p))
            blk.ffn_mid_quant.fit_values(pack_4d(f2_vals))

        # 3. deep_quant
        deep_vals = []
        for ids_p, mask_p in iter_batches():
            x, _ = self._run_prefix_to_block(ids_p, mask_p, len(self.blocks))
            deep_vals.append(collect_4d(stdnorm_4d(x, mask_p), mask_p))
        self.deep_quant.fit_values(pack_4d(deep_vals))

    @torch.no_grad()
    def _run_prefix_to_block(self, ids_p: Tensor, mask_p: Tensor, stop_idx: int) -> tuple[Tensor, Tensor]:
        assert self.embed_quant is not None and self.embed_out is not None
        invalid = ~mask_p[None, :, :, None]
        s_e = self.embed_quant(stdnorm_4d(self._embed_u(ids_p, mask_p), mask_p), mask_p)[0]
        x = self.embed_out(s_e).masked_fill(invalid, 0)
        for idx in range(stop_idx):
            x, _, _ = self.blocks[idx](x, mask_p, s_in_override=(s_e if idx == 0 else None))
        return x, s_e


def build_allspike_model(
    cfg: dict,
    *,
    seed: int,
    n_layers: int = 2,
    steps: int = 1,
    width: int = 128,
    heads: int = 4,
    ff_width: int = 256,
) -> AllSpikeLM:
    """Build an AllSpikeLM with strictly shared initialization across all arms of a seed."""
    torch.manual_seed(seed)
    return AllSpikeLM(
        continuous_ref=bool(cfg.get("continuous_ref", False)),
        embed_mode=cfg.get("embed_mode", "binary"),
        in_mode=cfg.get("in_mode", "binary"),
        qk_mode=cfg.get("qk_mode", "binary"),
        v_mode=cfg.get("v_mode", "binary"),
        ffn_mode=cfg.get("ffn_mode", "binary"),
        deep_mode=cfg.get("deep_mode", "binary"),
        mapping=cfg.get("mapping", "exp2_intshift"),
        n_layers=n_layers,
        steps=steps,
        width=width,
        heads=heads,
        ff_width=ff_width,
    )


def smoke_arm_configs() -> list[dict]:
    """9-arm Route 1 diagnostic panel: continuous ref + all B/S/M + 5 single-site +S probes."""
    base = dict(embed_mode="binary", in_mode="binary", qk_mode="binary", v_mode="binary", ffn_mode="binary", deep_mode="binary")
    return [
        {"name": "ref:C_gelu_softmax", "continuous_ref": True},
        {"name": "spike:all_B", **base},
        {
            "name": "spike:all_S",
            "embed_mode": "signed",
            "in_mode": "signed",
            "qk_mode": "signed",
            "v_mode": "signed",
            "ffn_mode": "signed",
            "deep_mode": "signed",
        },
        {
            "name": "spike:all_M",
            "embed_mode": "magnitude",
            "in_mode": "magnitude",
            "qk_mode": "magnitude",
            "v_mode": "magnitude",
            "ffn_mode": "magnitude",
            "deep_mode": "magnitude",
        },
        {"name": "spike:+E", **{**base, "embed_mode": "signed"}},
        {"name": "spike:+A_qk", **{**base, "qk_mode": "signed"}},
        {"name": "spike:+V", **{**base, "v_mode": "signed"}},
        {"name": "spike:+F_ffn", **{**base, "ffn_mode": "signed"}},
        {"name": "spike:+D_readout", **{**base, "deep_mode": "signed"}},
    ]


def route1_full_arm_configs() -> list[dict]:
    """17-arm compact Route 1 matrix:
      - 8-cell Resolution-IV half-fraction over (E, A[QK+V], F[FFN], D) with D = E*A*F
      - 5 reverse leave-one-out arms from SSSS (splitting QK vs V)
      - 4 controls: continuous ref + 3 targeted M controls (F/V/D = M while QK stays S)
    """
    ch_to_mode = {"B": "binary", "S": "signed"}
    res4_codes = ("BBBB", "BBSS", "BSBS", "BSSB", "SBBS", "SBSB", "SSBB", "SSSS")
    arms: list[dict] = [{"name": "ref:C_gelu_softmax", "continuous_ref": True}]
    for code in res4_codes:
        em, am, fm, dm = (ch_to_mode[c] for c in code)
        arms.append(
            {
                "name": f"r1:{code}",
                "embed_mode": em,
                "in_mode": em,
                "qk_mode": am,
                "v_mode": am,
                "ffn_mode": fm,
                "deep_mode": dm,
            }
        )

    all_s = dict(
        embed_mode="signed",
        in_mode="signed",
        qk_mode="signed",
        v_mode="signed",
        ffn_mode="signed",
        deep_mode="signed",
    )
    # 5 reverse leave-one-out (S -> B), splitting Attention into QK vs V
    arms.extend(
        [
            {"name": "r1:S-E", **{**all_s, "embed_mode": "binary", "in_mode": "binary"}},
            {"name": "r1:S-QK", **{**all_s, "qk_mode": "binary"}},
            {"name": "r1:S-V", **{**all_s, "v_mode": "binary"}},
            {"name": "r1:S-F", **{**all_s, "ffn_mode": "binary"}},
            {"name": "r1:S-D", **{**all_s, "deep_mode": "binary"}},
        ]
    )
    # 3 targeted M controls (dual-tail folded {0,+1}) with QK kept signed (uncontaminated)
    arms.extend(
        [
            {"name": "r1:M-V", **{**all_s, "v_mode": "magnitude"}},
            {"name": "r1:M-F", **{**all_s, "ffn_mode": "magnitude"}},
            {"name": "r1:M-D", **{**all_s, "deep_mode": "magnitude"}},
        ]
    )
    return arms


def route1_probe_arm_configs() -> list[dict]:
    """4 surgical mechanism probes isolating dual-tail gradient (M) vs true sign (S):
      - r1:P-S-QK-V     : E=S, QK=B, V=B, F=S, D=S (exact S anchor for E-triad + all-binary attn test)
      - r1:P-MBSS       : E=M, QK=B, V=B, F=S, D=S (exact M middle of BBSS / MBSS / SBSS triad on E)
      - r1:P-M-all-noQK : E=M, QK=B, V=M, F=M, D=M (100% unsigned {0,+1} twin of #1 champion r1:S-QK!)
      - r1:P-S-QK-MD    : E=S, QK=B, V=S, F=S, D=M (verifies D=M on #1 champion r1:S-QK)
    """
    return [
        {
            "name": "r1:P-S-QK-V",
            "embed_mode": "signed",
            "in_mode": "signed",
            "qk_mode": "binary",
            "v_mode": "binary",
            "ffn_mode": "signed",
            "deep_mode": "signed",
        },
        {
            "name": "r1:P-MBSS",
            "embed_mode": "magnitude",
            "in_mode": "magnitude",
            "qk_mode": "binary",
            "v_mode": "binary",
            "ffn_mode": "signed",
            "deep_mode": "signed",
        },
        {
            "name": "r1:P-M-all-noQK",
            "embed_mode": "magnitude",
            "in_mode": "magnitude",
            "qk_mode": "binary",
            "v_mode": "magnitude",
            "ffn_mode": "magnitude",
            "deep_mode": "magnitude",
        },
        {
            "name": "r1:P-S-QK-MD",
            "embed_mode": "signed",
            "in_mode": "signed",
            "qk_mode": "binary",
            "v_mode": "signed",
            "ffn_mode": "signed",
            "deep_mode": "magnitude",
        },
    ]


def get_arm_configs(arm_set: str) -> list[dict]:
    if arm_set == "smoke9":
        return smoke_arm_configs()
    if arm_set == "route1_full":
        return route1_full_arm_configs()
    if arm_set == "route1_probes":
        return route1_probe_arm_configs()
    if arm_set == "pair":
        return [a for a in smoke_arm_configs() if a["name"] in ("ref:C_gelu_softmax", "spike:all_B", "spike:all_S")]
    raise ValueError(f"unknown arm_set: {arm_set!r}")


def analyze_route1_full(results: list[dict], *, split_key: str = "val") -> dict:
    """Exact Resolution-IV 4-factor ANOVA + LOO (QK/V split) + targeted M controls.

    Averages across seeds when multiple runs share an arm name.
    """
    grouped: dict[str, list[float]] = {}
    for r in results:
        blk = r.get(split_key)
        if blk is None:
            continue
        grouped.setdefault(r["name"], []).append(float(blk["nll"]))
    by_name = {k: sum(vs) / len(vs) for k, vs in grouped.items()}
    res4_codes = ("BBBB", "BBSS", "BSBS", "BSSB", "SBBS", "SBSB", "SSBB", "SSSS")
    if not all(f"r1:{c}" in by_name for c in res4_codes):
        return {}

    def sgn(ch: str) -> float:
        return 1.0 if ch == "S" else -1.0

    y = {c: by_name[f"r1:{c}"] for c in res4_codes}
    grand = sum(y.values()) / 8.0
    eff = {
        "E": sum(sgn(c[0]) * v for c, v in y.items()) / 4.0,
        "A": sum(sgn(c[1]) * v for c, v in y.items()) / 4.0,
        "F": sum(sgn(c[2]) * v for c, v in y.items()) / 4.0,
        "D": sum(sgn(c[3]) * v for c, v in y.items()) / 4.0,
        "EA+FD": sum(sgn(c[0]) * sgn(c[1]) * v for c, v in y.items()) / 4.0,
        "EF+AD": sum(sgn(c[0]) * sgn(c[2]) * v for c, v in y.items()) / 4.0,
        "ED+AF": sum(sgn(c[0]) * sgn(c[3]) * v for c, v in y.items()) / 4.0,
    }
    ss_tot = sum((v - grand) ** 2 for v in y.values())
    var_share = {k: (2.0 * (v**2) / ss_tot if ss_tot > 0 else 0.0) for k, v in eff.items()}

    ssss = y["SSSS"]
    loo = {}
    for site in ("E", "QK", "V", "F", "D"):
        key = f"r1:S-{site}"
        if key in by_name:
            loo[site] = by_name[key] - ssss

    m_ctrl = {}
    for site in ("V", "F", "D"):
        key = f"r1:M-{site}"
        if key in by_name:
            m_ctrl[site] = by_name[key] - ssss

    return {
        "split": split_key,
        "grand_mean_nll": grand,
        "res4_effects_nll": eff,
        "res4_var_share": var_share,
        "loo_drop_from_SSSS_nll": loo,
        "targeted_M_vs_SSSS_nll": m_ctrl,
        "SSSS_vs_BBBB_nll": ssss - y["BBBB"],
    }


@torch.no_grad()
def evaluate_smoke(
    model: AllSpikeLM,
    split: ByteLMSplit,
    device: torch.device,
    *,
    max_windows: int = 0,
    collect_details: bool = True,
) -> dict:
    """Evaluate AllSpikeLM on full split (max_windows<=0) or fixed prefix."""
    model.eval()
    n_win = len(split.inputs) if max_windows <= 0 else min(len(split.inputs), max_windows)
    loss_sum = 0.0
    correct = 0
    cnt = 0

    site_acc: dict[str, list[float]] = {}

    def add_site(key: str, d: dict[str, float] | None) -> None:
        if d is None:
            return
        acc = site_acc.setdefault(key, [0.0, 0.0, 0.0])
        acc[0] += d["events"]
        acc[1] += d["neg"]
        acc[2] += d["denom"]

    for start in range(0, n_win, BATCH_SIZE):
        stop = min(start + BATCH_SIZE, n_win)
        inp = split.inputs[start:stop].to(device)
        tgt = split.targets[start:stop].to(device)
        vm = split.valid_mask[start:stop].to(device)
        tm = split.target_mask[start:stop].to(device)

        if collect_details:
            logits, _, stats = model(inp, vm, details=True)
        else:
            logits, _ = model(inp, vm, details=False)
            stats = None
        ce = F.cross_entropy(logits.reshape(-1, model.vocab_size), tgt.reshape(-1), reduction="none").reshape_as(tgt)
        loss_sum += float(ce[tm].double().sum().item())
        correct += int((logits.argmax(dim=-1)[tm] == tgt[tm]).sum().item())
        cnt += int(tm.sum().item())

        if collect_details and stats is not None and not model.continuous_ref:
            add_site("E", stats["embed"])
            add_site("D", stats["deep"])
            for bst in stats["blocks"]:
                for k, v in bst.items():
                    add_site(k, v)

    nll = loss_sum / max(cnt, 1)
    sites_out = {}
    for k, (ev, ng, den) in sorted(site_acc.items()):
        sites_out[k] = {
            "rate": ev / max(den, 1.0),
            "neg_share": (ng / ev) if ev > 0 else 0.0,
        }
    return {
        "n_windows": n_win,
        "n_targets": cnt,
        "nll": nll,
        "bpb": nll / math.log(2.0),
        "ppl": math.exp(min(nll, 20.0)),
        "acc": correct / max(cnt, 1),
        "sites": sites_out,
    }


def _safe_arm_filename(name: str) -> str:
    return name.replace(":", "_").replace("/", "_")


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def run_smoke_arm(
    cfg: dict,
    data_train: ByteLMSplit,
    data_val: ByteLMSplit,
    *,
    seed: int,
    steps_T: int,
    n_layers: int,
    max_steps: int,
    eval_every: int,
    val_windows: int,
    calib_windows: int,
    lr: float,
    rate_lambda: float,
    device: torch.device,
    data_test: ByteLMSplit | None = None,
) -> dict:
    t0 = time.perf_counter()
    model = build_allspike_model(cfg, seed=seed, n_layers=n_layers, steps=steps_T).to(device)
    model.calibrate(data_train, max_windows=min(CALIB_WINDOWS, calib_windows))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = min(300, max(1, max_steps // 6))
    n_train = len(data_train.inputs)
    gen = torch.Generator(device="cpu").manual_seed(seed * 10007 + 1337)

    history: list[dict] = []
    best_nll = float("inf")
    best_step = 0
    best_state: dict[str, Tensor] | None = None

    train_loss_last = 0.0
    grad_norm_last = 0.0
    for step in range(1, max_steps + 1):
        model.train()
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, max_steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_train, (BATCH_SIZE,), generator=gen)
        inp = data_train.inputs[idx].to(device)
        tgt = data_train.targets[idx].to(device)
        vm = data_train.valid_mask[idx].to(device)
        tm = data_train.target_mask[idx].to(device)

        opt.zero_grad(set_to_none=True)
        logits, rate_loss = model(inp, vm)
        ce = F.cross_entropy(logits.reshape(-1, model.vocab_size), tgt.reshape(-1), reduction="none").reshape_as(tgt)
        ce_mean = ce[tm].mean()
        loss = ce_mean + rate_lambda * rate_loss
        loss.backward()
        grad_norm_last = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        train_loss_last = float(ce_mean.item())

        if (eval_every > 0 and step % eval_every == 0) or step == max_steps:
            ev = evaluate_smoke(model, data_val, device, max_windows=val_windows, collect_details=False)
            history.append(
                {
                    "step": step,
                    "val_nll": ev["nll"],
                    "val_bpb": ev["bpb"],
                    "val_ppl": ev["ppl"],
                    "val_acc": ev["acc"],
                }
            )
            if ev["nll"] < best_nll:
                best_nll = ev["nll"]
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    val = evaluate_smoke(model, data_val, device, max_windows=val_windows, collect_details=True)
    heldout = (
        evaluate_smoke(model, data_test, device, max_windows=0, collect_details=True)
        if data_test is not None
        else None
    )
    elapsed = time.perf_counter() - t0
    return {
        "name": cfg["name"],
        "seed": seed,
        "steps_T": steps_T,
        "n_layers": n_layers,
        "max_steps": max_steps,
        "best_step": best_step,
        "params": n_params,
        "train_loss_last": train_loss_last,
        "grad_norm_last": grad_norm_last,
        "history": history,
        "val": val,
        "heldout_test": heldout,
        "elapsed_seconds": elapsed,
    }


def _print_route1_analysis(title: str, analysis: dict) -> None:
    if not analysis:
        return
    print(f"\n=== {title} ===")
    print(f"  SSSS vs BBBB: {analysis['SSSS_vs_BBBB_nll']:+.4f} nats")
    for k, v in analysis["res4_effects_nll"].items():
        pct = analysis["res4_var_share"][k] * 100.0
        print(f"  Res-IV {k:<5} : {v:+.4f} nats  (var share {pct:5.1f}%)")
    print(
        "  LOO drop (S->B from SSSS): "
        + ", ".join(f"{k}:{v:+.4f}" for k, v in analysis["loo_drop_from_SSSS_nll"].items())
    )
    print(
        "  Targeted M (S->M from SSSS): "
        + ", ".join(f"{k}:{v:+.4f}" for k, v in analysis["targeted_M_vs_SSSS_nll"].items())
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Route 1 All-Spiking Causal Byte LM (Smoke & Formal Resumable)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("PolarAttention/results/pa-allspike-route1"))
    parser.add_argument(
        "--arm-set", type=str, default="route1_full", choices=("smoke9", "route1_full", "route1_probes", "pair")
    )
    parser.add_argument("--steps-t", type=int, default=1, help="Temporal spike slots T (default 1 for tight channel)")
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--eval-every", type=int, default=1000, help="Evaluate internal_val every N steps (0=end only)")
    parser.add_argument("--val-windows", type=int, default=0, help="0 = full internal_val; >0 = prefix slice")
    parser.add_argument("--calib-windows", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--rate-lambda", type=float, default=0.50)
    parser.add_argument("--seeds", type=str, default="0", help="Comma-separated seeds, e.g. '0' or '0,1,2'")
    parser.add_argument("--seed", type=int, default=None, help="Single seed shorthand (overrides --seeds)")
    parser.add_argument("--eval-test", action="store_true", help="Evaluate best val checkpoint on sealed heldout_test")
    parser.add_argument("--no-cache", action="store_true", help="Ignore existing per-unit cache files")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--quick-pair", action="store_true", help="Deprecated alias for --arm-set pair")
    args = parser.parse_args(argv)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    seeds = [args.seed] if args.seed is not None else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    arm_set = "pair" if args.quick_pair else args.arm_set
    arms = get_arm_configs(arm_set)

    data = prepare_corpus(args.data_dir, load_test=args.eval_test)
    val_label = "FULL" if args.val_windows <= 0 else str(args.val_windows)
    test_label = "ENABLED (one-shot on best val)" if args.eval_test else "SEALED (never opened)"
    print(
        f"=== Route 1 All-Spiking ({arm_set}, {len(arms)} arms) | seeds={seeds} | T={args.steps_t} | L={args.n_layers} | "
        f"steps={args.max_steps} | eval_every={args.eval_every} | val_win={val_label} | test={test_label} | device={device} ===",
        flush=True,
    )

    units_dir = args.out_dir / f"units_{arm_set}_T{args.steps_t}_L{args.n_layers}_s{args.max_steps}"
    units_dir.mkdir(parents=True, exist_ok=True)

    results = []
    t_all = time.perf_counter()
    for seed in seeds:
        print(f"\n--- Seed {seed} ---", flush=True)
        for cfg in arms:
            unit_path = units_dir / f"{_safe_arm_filename(cfg['name'])}__seed{seed}.json"
            cached = False
            if unit_path.is_file() and not args.no_cache:
                res = json.loads(unit_path.read_text(encoding="utf-8"))
                if (not args.eval_test) or (res.get("heldout_test") is not None):
                    cached = True
            if not cached:
                res = run_smoke_arm(
                    cfg,
                    data.train,
                    data.internal_val,
                    seed=seed,
                    steps_T=args.steps_t,
                    n_layers=args.n_layers,
                    max_steps=args.max_steps,
                    eval_every=args.eval_every,
                    val_windows=args.val_windows,
                    calib_windows=args.calib_windows,
                    lr=args.lr,
                    rate_lambda=args.rate_lambda,
                    device=device,
                    data_test=(data.heldout_test if args.eval_test else None),
                )
                _atomic_write_json(unit_path, res)
            results.append(res)
            v = res["val"]
            site_str = " ".join(
                f"{k}:{s['rate']:.2f}({s['neg_share']*100:.0f}%)"
                for k, s in v["sites"].items()
                if k in ("E", "q", "v", "f2", "D")
            )
            test_str = ""
            if res.get("heldout_test") is not None:
                ht = res["heldout_test"]
                test_str = f" | test={ht['nll']:.4f}({ht['acc']*100:5.2f}%)"
            tag_c = " [cached]" if cached else ""
            print(
                f"  {res['name']:<18} | val={v['nll']:.4f} (ppl={v['ppl']:5.2f}, acc={v['acc']*100:5.2f}%, st {res['best_step']:>4d})"
                f"{test_str} | {site_str} | {res['elapsed_seconds']:.1f}s{tag_c}",
                flush=True,
            )

    analysis_val = analyze_route1_full(results, split_key="val") if arm_set == "route1_full" else {}
    analysis_test = (
        analyze_route1_full(results, split_key="heldout_test")
        if (arm_set == "route1_full" and args.eval_test)
        else {}
    )
    _print_route1_analysis("Route 1 Resolution-IV & LOO / Targeted-M (Internal Val)", analysis_val)
    _print_route1_analysis("Route 1 Resolution-IV & LOO / Targeted-M (Sealed Heldout Test)", analysis_test)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seed_tag = "".join(str(s) for s in seeds)
    out_path = args.out_dir / f"summary_{arm_set}_T{args.steps_t}_L{args.n_layers}_s{args.max_steps}_seeds{seed_tag}.json"
    payload = {
        "version": VERSION,
        "arm_set": arm_set,
        "steps_T": args.steps_t,
        "n_layers": args.n_layers,
        "max_steps": args.max_steps,
        "eval_every": args.eval_every,
        "val_windows": args.val_windows,
        "calib_windows": args.calib_windows,
        "eval_test": args.eval_test,
        "lr": args.lr,
        "rate_lambda": args.rate_lambda,
        "seeds": seeds,
        "device": str(device),
        "elapsed_seconds": time.perf_counter() - t_all,
        "analysis_val": analysis_val,
        "analysis_test": analysis_test,
        "results": results,
    }
    _atomic_write_json(out_path, payload)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\nSaved Route 1 summary to {out_path} (SHA-256: {sha}, total {payload['elapsed_seconds']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
