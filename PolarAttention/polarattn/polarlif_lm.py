"""Minimal, clean PolarLIF (PTC-LIF) integration into Route 1 All-Spiking Causal Byte LM.

Design principles (strictly obeying frozen manifest boundaries):
  1. NEVER modifies ``PolarLIF/ptc_lif/neuron.py`` or ``PolarAttention/polarattn/allspike_lm.py``.
  2. Runs ``ptc_lif.neuron.PTCLIF`` causally along the token sequence axis ``L`` (with ``T = 1``),
     so cross-token membrane dynamics ``U_l = beta(s_{l-1}, V_{l-1}) * V_{l-1} + I_l`` are genuinely
     active rather than degenerating at ``T = 1``.
  3. Starts from the Route 1 #1 champion ``r1:S-QK`` (``E=S, QK=B, V=S, F=S, D=S, exp2_intshift``)
     and replaces a single signed site (default: deep readout ``D``; optionally ``E``) with
     ``SeqPTCLIFSite`` to compare the exact ladder:
       stateless (r1:S-QK) -> shared -> event -> polarity (+ B3-style magnitude_calibrated).
  4. Preserves paired backbone initialization, exact valid_mask isolation, causal prefix
     invariance, rate-matched sparsity (``target = 0.20``), and full PolarLIF branch / residual /
     surrogate diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

# Ensure sibling subprojects are importable when invoked directly.
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("PolarLIF", "PolarEncoder"):
    _p = str(_REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ptc_lif.neuron import PTCLIF  # noqa: E402

from .allspike_lm import (  # noqa: E402
    AllSpikeLM,
    DEFAULT_DATA_DIR,
    _RATE_TARGET,
    _atomic_write_json,
    _code_audit,
    _rate_loss_4d,
    _safe_arm_filename,
    stdnorm_4d,
)
from .attention import _inverse_softplus, check_mask  # noqa: E402
from .e1_lm import BATCH_SIZE, CALIB_WINDOWS, ByteLMSplit, E1Data, prepare_corpus  # noqa: E402

VERSION = "pa-polarlif-lm-v1"
_MIN_THETA = 0.001
_MIN_INITIAL_THETA = 0.05
_SURROGATE_HALF_WIDTH = 0.5
_LIF_VARIANTS = ("shared", "event", "polarity", "magnitude", "magnitude_calibrated")
_LIF_SITES = ("none", "D", "E")
_LIF_AXES = ("seq_L", "slot_T")


class _SignedEvent(torch.autograd.Function):
    """Differentiable firing-event indicator ``1[|U| >= 1]`` matching PTCLIF's surrogate window.

    Backward uses ``+tri(U - 1) - tri(U + 1)`` with half-width 0.5 (exact mirror of
    ``polarenc._HardPolar``'s event branch and ``ptc_lif._SignedSpike``'s support):
      - For ``U in (0.5, 1.5)``: increasing ``U`` increases firing probability.
      - For ``U in (-1.5, -0.5)``: decreasing ``U`` (more negative) increases firing probability.
    """

    @staticmethod
    def forward(ctx, potential: Tensor) -> Tensor:
        ctx.save_for_backward(potential)
        return ((potential >= 1) | (potential <= -1)).to(potential.dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        (potential,) = ctx.saved_tensors
        pos = (1.0 - (potential - 1.0).abs() / _SURROGATE_HALF_WIDTH).clamp_min(0.0) / _SURROGATE_HALF_WIDTH
        neg = (1.0 - (potential + 1.0).abs() / _SURROGATE_HALF_WIDTH).clamp_min(0.0) / _SURROGATE_HALF_WIDTH
        return grad_output * (pos - neg)


class SeqPTCLIFSite(nn.Module):
    """PTCLIF wrapper operating on ``[T, B, L, C]`` normalized inputs along ``seq_L`` or ``slot_T``.

    - ``seq_L``: recurses causally along token axis ``L`` (batching ``T*B`` into one ``L``-step pass).
    - ``slot_T``: recurses along multi-step encoding axis ``T`` (within each token, ``T``-step pass).
    Divides unit-std input by per-slot learnable ``theta`` (shape ``(T,)``) and calls unmodified
    ``ptc_lif.neuron.PTCLIF``.
    """

    def __init__(
        self,
        channels: int,
        steps: int,
        variant: str = "shared",
        *,
        axis: str = "seq_L",
        reset: str = "soft",
        gate_calibration: tuple[Tensor, Tensor] | None = None,
        init_theta: float = 1.5,
    ) -> None:
        super().__init__()
        if variant not in _LIF_VARIANTS:
            raise ValueError(f"unknown PTCLIF variant: {variant!r}")
        if axis not in _LIF_AXES:
            raise ValueError(f"unknown PTCLIF axis: {axis!r}")
        if steps < 1:
            raise ValueError("steps must be >= 1")
        if axis == "slot_T" and steps < 2:
            raise ValueError("slot_T recurrence requires steps >= 2")
        if init_theta <= _MIN_THETA:
            raise ValueError("init_theta must exceed _MIN_THETA")

        self.channels = channels
        self.steps = steps
        self.variant = variant
        self.axis = axis
        self.reset = reset
        self.rho = nn.Parameter(_inverse_softplus(torch.full((steps,), init_theta - _MIN_THETA)))
        self.neuron = PTCLIF(
            channels,
            variant=variant,
            reset=reset,
            gate_calibration=gate_calibration,
        )

    @property
    def theta(self) -> Tensor:
        return _MIN_THETA + F.softplus(self.rho)

    def forward(
        self,
        u_norm: Tensor,
        valid_mask: Tensor,
        *,
        diagnostics: bool = False,
    ) -> tuple[Tensor, Tensor, dict | None]:
        if u_norm.ndim != 4 or u_norm.shape[0] != self.steps or u_norm.shape[-1] != self.channels:
            raise ValueError(
                f"expected u_norm [T={self.steps}, B, L, C={self.channels}], got {tuple(u_norm.shape)}"
            )
        check_mask(valid_mask, u_norm.shape[1], u_norm.shape[2], u_norm.device)
        invalid = ~valid_mask[None, :, :, None]

        T, B, L, C = u_norm.shape
        theta = self.theta
        scaled = (u_norm / theta[:, None, None, None]).masked_fill(invalid, 0.0)

        if self.axis == "seq_L":
            # Batch T and B together -> [L, T*B, C], keeping a single L-step PTCLIF pass even for T>1.
            curr = scaled.permute(2, 0, 1, 3).reshape(L, T * B, C).contiguous()
            out = self.neuron(curr)
            spikes = out.spikes.reshape(L, T, B, C).permute(1, 2, 0, 3).masked_fill(invalid, 0.0)
            pre_reset = out.pre_reset.reshape(L, T, B, C).permute(1, 2, 0, 3)
            post_reset = out.post_reset.reshape(L, T, B, C).permute(1, 2, 0, 3) if diagnostics else None
        else:
            # Recurse across encoding slots T within each token -> [T, B*L, C].
            curr = scaled.reshape(T, B * L, C).contiguous()
            out = self.neuron(curr)
            spikes = out.spikes.reshape(T, B, L, C).masked_fill(invalid, 0.0)
            pre_reset = out.pre_reset.reshape(T, B, L, C)
            post_reset = out.post_reset.reshape(T, B, L, C) if diagnostics else None

        events = _SignedEvent.apply(pre_reset).masked_fill(invalid, 0.0)

        stats = None
        if diagnostics:
            assert post_reset is not None
            stats = self._collect_diagnostics(spikes, pre_reset, post_reset, valid_mask)
        return spikes, events, stats

    @torch.no_grad()
    def _collect_diagnostics(
        self,
        spikes: Tensor,
        pre_reset: Tensor,
        post_reset: Tensor,
        valid_mask: Tensor,
    ) -> dict:
        base = _code_audit(spikes, valid_mask)
        valid = valid_mask[None, :, :, None].expand_as(spikes)
        pos_fired = (spikes > 0) & valid
        neg_fired = (spikes < 0) & valid

        # Per-slot event/denom breakdown to audit multi-step T rate balance
        slot_events = [float((((spikes[t] != 0) & valid[t]).sum().item())) for t in range(self.steps)]
        slot_denom = [float(valid[t].sum().item()) for t in range(self.steps)]

        # Surrogate active fraction: |U| in [0.5, 1.5]
        abs_u = pre_reset.abs()
        surr_active = ((abs_u >= 0.5) & (abs_u <= 1.5) & valid).sum().item()
        over_dead = ((abs_u > 1.5) & valid).sum().item()

        # Soft-reset residual health on fired positions that have a next step along the recurrence axis
        if self.axis == "seq_L":
            if spikes.shape[2] >= 2:
                valid_next = (valid_mask[:, :-1] & valid_mask[:, 1:])[None, :, :, None].expand_as(
                    spikes[:, :, :-1, :]
                )
                fired_next = (spikes[:, :, :-1, :] != 0) & valid_next
                res_fired = post_reset[:, :, :-1, :][fired_next]
                res_abs_sum = float(res_fired.abs().sum().item())
                res_zero_cnt = float((res_fired == 0).sum().item())
                res_cnt = float(res_fired.numel())
            else:
                res_abs_sum, res_zero_cnt, res_cnt = 0.0, 0.0, 0.0
        else:
            if spikes.shape[0] >= 2:
                valid_next = valid[:-1]
                fired_next = (spikes[:-1] != 0) & valid_next
                res_fired = post_reset[:-1][fired_next]
                res_abs_sum = float(res_fired.abs().sum().item())
                res_zero_cnt = float((res_fired == 0).sum().item())
                res_cnt = float(res_fired.numel())
            else:
                res_abs_sum, res_zero_cnt, res_cnt = 0.0, 0.0, 0.0

        # Effective branch retentions
        a = self.neuron.a.detach().float()
        beta_0 = a.sigmoid()
        if self.neuron.f is None:
            beta_pos = beta_0
            beta_neg = beta_0
        else:
            f = self.neuron.f.detach().float()
            if self.neuron.d is None:
                beta_pos = (a + f).sigmoid()
                beta_neg = beta_pos
            else:
                d = self.neuron.d.detach().float()
                beta_pos = (a + f + d).sigmoid()
                beta_neg = (a + f - d).sigmoid()

        beta_diff = (beta_pos - beta_neg).abs()
        base.update(
            {
                "pos_events": float(pos_fired.sum().item()),
                "neg_events": float(neg_fired.sum().item()),
                "slot_events": slot_events,
                "slot_denom": slot_denom,
                "surr_active_cnt": float(surr_active),
                "over_dead_cnt": float(over_dead),
                "res_abs_sum": res_abs_sum,
                "res_zero_cnt": res_zero_cnt,
                "res_cnt": res_cnt,
                "theta": float(self.theta.mean().item()),
                "theta_per_slot": [float(v) for v in self.theta.detach().cpu().tolist()],
                "beta_0_mean": float(beta_0.mean().item()),
                "beta_pos_mean": float(beta_pos.mean().item()),
                "beta_neg_mean": float(beta_neg.mean().item()),
                "beta_diff_mean": float(beta_diff.mean().item()),
                "beta_diff_max": float(beta_diff.max().item()),
            }
        )
        return base

    @torch.no_grad()
    def calibrate_theta(
        self,
        u_batches: list[tuple[Tensor, Tensor]],
        *,
        target_rate: float = _RATE_TARGET,
        lo: float = 0.25,
        hi: float = 8.0,
        iters: int = 28,
    ) -> float:
        """Per-slot 1D bisection on the exact PTCLIF recurrence so every slot starts at ``target_rate``."""
        thetas = [1.5] * self.steps

        if self.axis == "seq_L":
            for t in range(self.steps):

                def eval_rate_seq(theta_val: float, slot: int = t) -> float:
                    ev = 0.0
                    den = 0.0
                    inv_theta = 1.0 / theta_val
                    for u_norm, mask in u_batches:
                        invalid = ~mask[:, :, None]
                        scaled_t = (u_norm[slot] * inv_theta).masked_fill(invalid, 0.0)
                        out = self.neuron(scaled_t.transpose(0, 1).contiguous())
                        s = out.spikes.transpose(0, 1)
                        v = mask[:, :, None].expand_as(s)
                        ev += float(((s != 0) & v).sum().item())
                        den += float(v.sum().item())
                    return ev / max(den, 1.0)

                low, high = lo, hi
                while eval_rate_seq(low) < target_rate and low > _MIN_INITIAL_THETA:
                    low = max(_MIN_INITIAL_THETA, low * 0.5)
                while eval_rate_seq(high) > target_rate and high < 64.0:
                    high *= 2.0
                mid = 1.5
                for _ in range(iters):
                    mid = 0.5 * (low + high)
                    if eval_rate_seq(mid) > target_rate:
                        low = mid
                    else:
                        high = mid
                thetas[t] = mid
        else:
            # Sequential per-slot calibration for slot_T: slot t depends on calibrated slots 0..t-1.
            for t in range(self.steps):

                def eval_rate_slot(theta_val: float, slot: int = t) -> float:
                    ev = 0.0
                    den = 0.0
                    prefix_thetas = torch.tensor(
                        [*thetas[:slot], theta_val],
                        dtype=u_batches[0][0].dtype,
                        device=u_batches[0][0].device,
                    )
                    for u_norm, mask in u_batches:
                        B, L, C = u_norm.shape[1], u_norm.shape[2], u_norm.shape[3]
                        invalid = ~mask[None, :, :, None]
                        scaled_pref = (u_norm[: slot + 1] / prefix_thetas[:, None, None, None]).masked_fill(invalid, 0.0)
                        out = self.neuron(scaled_pref.reshape(slot + 1, B * L, C).contiguous())
                        s_t = out.spikes[slot].reshape(B, L, C)
                        v = mask[:, :, None].expand_as(s_t)
                        ev += float(((s_t != 0) & v).sum().item())
                        den += float(v.sum().item())
                    return ev / max(den, 1.0)

                low, high = lo, hi
                while eval_rate_slot(low) < target_rate and low > _MIN_INITIAL_THETA:
                    low = max(_MIN_INITIAL_THETA, low * 0.5)
                while eval_rate_slot(high) > target_rate and high < 64.0:
                    high *= 2.0
                mid = 1.5
                for _ in range(iters):
                    mid = 0.5 * (low + high)
                    if eval_rate_slot(mid) > target_rate:
                        low = mid
                    else:
                        high = mid
                thetas[t] = mid

        theta_t = torch.tensor(thetas, dtype=self.rho.dtype, device=self.rho.device)
        self.rho.copy_(_inverse_softplus(theta_t - _MIN_THETA))
        return float(self.theta.mean().item())


class PolarLIFLM(nn.Module):
    """Route 1 ``r1:S-QK`` All-Spiking Causal LM with optional single-site causal ``PTCLIF``.

    Wraps an identically-initialized ``AllSpikeLM`` backbone without modifying ``allspike_lm.py``
    or ``ptc_lif/neuron.py``.
    """

    def __init__(
        self,
        *,
        lif_site: str = "D",
        lif_variant: str = "polarity",
        lif_axis: str = "seq_L",
        lif_reset: str = "soft",
        gate_calibration: tuple[Tensor, Tensor] | None = None,
        embed_mode: str = "signed",
        in_mode: str = "signed",
        qk_mode: str = "binary",
        v_mode: str = "signed",
        ffn_mode: str = "signed",
        deep_mode: str = "signed",
        seed: int = 0,
        n_layers: int = 2,
        steps: int = 1,
        width: int = 128,
        heads: int = 4,
        ff_width: int = 256,
        mapping: str = "exp2_intshift",
    ) -> None:
        super().__init__()
        if lif_site not in _LIF_SITES:
            raise ValueError(f"lif_site must be in {_LIF_SITES}, got {lif_site!r}")
        if lif_site != "none" and lif_variant not in _LIF_VARIANTS:
            raise ValueError(f"unknown lif_variant: {lif_variant!r}")
        if lif_site != "none" and lif_axis not in _LIF_AXES:
            raise ValueError(f"unknown lif_axis: {lif_axis!r}")

        self.lif_site = lif_site
        self.lif_variant = lif_variant if lif_site != "none" else "stateless"
        self.lif_axis = lif_axis if lif_site != "none" else "none"
        self.lif_reset = lif_reset

        # Build the paired AllSpikeLM backbone with fixed seed so every arm starts from identical weights.
        torch.manual_seed(seed)
        self.backbone = AllSpikeLM(
            continuous_ref=False,
            embed_mode=embed_mode,
            in_mode=in_mode,
            qk_mode=qk_mode,
            v_mode=v_mode,
            ffn_mode=ffn_mode,
            deep_mode=deep_mode,
            mapping=mapping,
            n_layers=n_layers,
            steps=steps,
            width=width,
            heads=heads,
            ff_width=ff_width,
        )
        self.vocab_size = self.backbone.vocab_size
        self.lif_module: SeqPTCLIFSite | None = None

        if lif_site == "D":
            self.backbone.deep_quant = None
            self.lif_module = SeqPTCLIFSite(
                width,
                steps,
                variant=lif_variant,
                axis=lif_axis,
                reset=lif_reset,
                gate_calibration=gate_calibration,
            )
        elif lif_site == "E":
            self.backbone.embed_quant = None
            self.lif_module = SeqPTCLIFSite(
                width,
                steps,
                variant=lif_variant,
                axis=lif_axis,
                reset=lif_reset,
                gate_calibration=gate_calibration,
            )

    def forward(self, ids: Tensor, valid_mask: Tensor, *, details: bool = False):
        if self.lif_site == "none":
            return self.backbone(ids, valid_mask, details=details)

        bb = self.backbone
        assert self.lif_module is not None and bb.embed_out is not None
        orig_len = ids.shape[1]
        ids_p, mask_p = bb._pad_to_width(ids, valid_mask)
        check_mask(mask_p, ids_p.shape[0], ids_p.shape[1], ids_p.device)
        invalid = ~mask_p[None, :, :, None]

        u_emb = bb._embed_u(ids_p, mask_p)
        rate_terms: list[Tensor] = []
        audit_blocks: list[dict] = []
        audit_embed: dict | None = None
        audit_deep: dict | None = None
        lif_diag: dict | None = None

        if self.lif_site == "E":
            s_e, e_ev, lif_diag = self.lif_module(stdnorm_4d(u_emb, mask_p), mask_p, diagnostics=details)
            rate_terms.append(_rate_loss_4d(e_ev, mask_p))
            if details:
                audit_embed = _code_audit(s_e, mask_p)
        else:
            assert bb.embed_quant is not None
            s_e, e_ev, _ = bb.embed_quant(stdnorm_4d(u_emb, mask_p), mask_p, diagnostics=False)
            rate_terms.append(_rate_loss_4d(e_ev, mask_p))
            if details:
                audit_embed = _code_audit(s_e, mask_p)

        x = bb.embed_out(s_e).masked_fill(invalid, 0.0)
        for idx, blk in enumerate(bb.blocks):
            x, brl, bst = blk(x, mask_p, s_in_override=(s_e if idx == 0 else None), diagnostics=details)
            rate_terms.append(brl)
            if details and bst is not None:
                audit_blocks.append(bst)

        if self.lif_site == "D":
            deep, d_ev, lif_diag = self.lif_module(stdnorm_4d(x, mask_p), mask_p, diagnostics=details)
            rate_terms.append(_rate_loss_4d(d_ev, mask_p))
            if details:
                audit_deep = _code_audit(deep, mask_p)
        else:
            assert bb.deep_quant is not None
            deep, d_ev, _ = bb.deep_quant(stdnorm_4d(x, mask_p), mask_p, diagnostics=False)
            rate_terms.append(_rate_loss_4d(d_ev, mask_p))
            if details:
                audit_deep = _code_audit(deep, mask_p)

        rate_loss = sum(rate_terms)
        logits = bb.lm_head(deep.permute(1, 2, 0, 3).flatten(2))[:, :orig_len, :]
        if details:
            return logits, rate_loss, {
                "embed": audit_embed,
                "blocks": audit_blocks,
                "deep": audit_deep,
                "lif": lif_diag,
            }
        return logits, rate_loss

    @torch.no_grad()
    def calibrate(self, split: ByteLMSplit, *, max_windows: int = CALIB_WINDOWS, batch_size: int = BATCH_SIZE) -> None:
        if self.lif_site == "none":
            self.backbone.calibrate(split, max_windows=max_windows, batch_size=batch_size)
            return

        self.eval()
        bb = self.backbone
        assert self.lif_module is not None and bb.embed_out is not None
        device = bb.token_embedding.weight.device
        n_cal = min(len(split.inputs), max_windows)

        def iter_batches():
            for s in range(0, n_cal, batch_size):
                e = min(s + batch_size, n_cal)
                yield bb._pad_to_width(split.inputs[s:e].to(device), split.valid_mask[s:e].to(device))

        def pack_4d(chunks: list[Tensor]) -> Tensor:
            return torch.cat(chunks, dim=1).cpu()

        def pack_5d(chunks: list[Tensor]) -> Tensor:
            return torch.cat(chunks, dim=2).cpu()

        def collect_4d(t: Tensor, mask_p: Tensor) -> Tensor:
            return t[:, mask_p, :].flatten(1).cpu()

        def collect_5d(t: Tensor, mask_p: Tensor) -> Tensor:
            return t.permute(0, 2, 1, 3, 4)[:, :, mask_p, :].flatten(2).cpu()

        def run_prefix(ids_p: Tensor, mask_p: Tensor, stop_idx: int) -> tuple[Tensor, Tensor]:
            invalid = ~mask_p[None, :, :, None]
            u_e = stdnorm_4d(bb._embed_u(ids_p, mask_p), mask_p)
            if self.lif_site == "E":
                s_e = self.lif_module(u_e, mask_p)[0]
            else:
                assert bb.embed_quant is not None
                s_e = bb.embed_quant(u_e, mask_p)[0]
            x = bb.embed_out(s_e).masked_fill(invalid, 0.0)
            for idx in range(stop_idx):
                x, _, _ = bb.blocks[idx](x, mask_p, s_in_override=(s_e if idx == 0 else None))
            return x, s_e

        # 1. Embed site
        if self.lif_site == "E":
            u_list = [(stdnorm_4d(bb._embed_u(ids_p, mask_p), mask_p), mask_p) for ids_p, mask_p in iter_batches()]
            self.lif_module.calibrate_theta(u_list)
        else:
            assert bb.embed_quant is not None
            emb_vals = [collect_4d(stdnorm_4d(bb._embed_u(ids_p, mask_p), mask_p), mask_p) for ids_p, mask_p in iter_batches()]
            bb.embed_quant.fit_values(pack_4d(emb_vals))

        # 2. Blocks
        for b_idx, blk in enumerate(bb.blocks):
            if blk.in_quant is not None:
                in_vals = []
                for ids_p, mask_p in iter_batches():
                    x, _ = run_prefix(ids_p, mask_p, b_idx)
                    in_vals.append(collect_4d(stdnorm_4d(x, mask_p), mask_p))
                blk.in_quant.fit_values(pack_4d(in_vals))

            qv, kv, vv = [], [], []
            for ids_p, mask_p in iter_batches():
                x, s_e = run_prefix(ids_p, mask_p, b_idx)
                s_in = s_e if blk.in_quant is None else blk.in_quant(stdnorm_4d(x, mask_p), mask_p)[0]
                uq, uk, uv = blk.attn.project_pre(s_in, mask_p)
                qv.append(collect_5d(uq, mask_p))
                kv.append(collect_5d(uk, mask_p))
                vv.append(collect_5d(uv, mask_p))
            blk.attn.q_quant.fit_values(pack_5d(qv))
            blk.attn.k_quant.fit_values(pack_5d(kv))
            blk.attn.v_quant.fit_values(pack_5d(vv))

            f1_vals = []
            for ids_p, mask_p in iter_batches():
                x, s_e = run_prefix(ids_p, mask_p, b_idx)
                s_in = s_e if blk.in_quant is None else blk.in_quant(stdnorm_4d(x, mask_p), mask_p)[0]
                mixed, _, _ = blk.attn(s_in, mask_p)
                x_mid = (x + mixed).masked_fill(~mask_p[None, :, :, None], 0.0)
                f1_vals.append(collect_4d(stdnorm_4d(x_mid, mask_p), mask_p))
            blk.ffn_in_quant.fit_values(pack_4d(f1_vals))

            f2_vals = []
            for ids_p, mask_p in iter_batches():
                x, s_e = run_prefix(ids_p, mask_p, b_idx)
                s_in = s_e if blk.in_quant is None else blk.in_quant(stdnorm_4d(x, mask_p), mask_p)[0]
                mixed, _, _ = blk.attn(s_in, mask_p)
                x_mid = (x + mixed).masked_fill(~mask_p[None, :, :, None], 0.0)
                s_f1 = blk.ffn_in_quant(stdnorm_4d(x_mid, mask_p), mask_p)[0]
                h_ff = blk.fc1(s_f1).masked_fill(~mask_p[None, :, :, None], 0.0)
                f2_vals.append(collect_4d(stdnorm_4d(h_ff, mask_p), mask_p))
            blk.ffn_mid_quant.fit_values(pack_4d(f2_vals))

        # 3. Deep site
        if self.lif_site == "D":
            u_list = []
            for ids_p, mask_p in iter_batches():
                x, _ = run_prefix(ids_p, mask_p, len(bb.blocks))
                u_list.append((stdnorm_4d(x, mask_p), mask_p))
            self.lif_module.calibrate_theta(u_list)
        else:
            assert bb.deep_quant is not None
            deep_vals = []
            for ids_p, mask_p in iter_batches():
                x, _ = run_prefix(ids_p, mask_p, len(bb.blocks))
                deep_vals.append(collect_4d(stdnorm_4d(x, mask_p), mask_p))
            bb.deep_quant.fit_values(pack_4d(deep_vals))


@torch.no_grad()
def calibrate_magnitude_from_event_model(
    event_model: PolarLIFLM,
    split: ByteLMSplit,
    device: torch.device,
    *,
    max_windows: int = CALIB_WINDOWS,
    batch_size: int = BATCH_SIZE,
    min_channel_events: int = 128,
    target_g: float = 0.8,
    min_h: float = 0.25,
) -> tuple[Tensor, Tensor]:
    """Compute B3-style fixed per-channel ``(gate_m, gate_h)`` buffers from a trained ``event`` model.

    Follows ``PolarLIF/ptc_lif/shd_b3_gate.py`` exactly: collects ``z = log1p(|V_post_reset|)``
    over fired positions that have a valid next token, computes per-channel 10%/90% quantiles
    (with pooled fallback for sparse channels), and sets
    ``m = (q10 + q90) / 2``, ``h = max((q90 - q10) / (2 * atanh(0.8)), 0.25)``.
    """
    if event_model.lif_site == "none" or event_model.lif_module is None:
        raise ValueError("event_model must have an active lif_module")
    event_model.eval()
    bb = event_model.backbone
    lif = event_model.lif_module
    n_cal = min(len(split.inputs), max_windows)
    channels = lif.channels
    per_ch: list[list[np.ndarray]] = [[] for _ in range(channels)]

    for start in range(0, n_cal, batch_size):
        stop = min(start + batch_size, n_cal)
        ids_p, mask_p = bb._pad_to_width(split.inputs[start:stop].to(device), split.valid_mask[start:stop].to(device))
        invalid = ~mask_p[None, :, :, None]
        if event_model.lif_site == "E":
            u_norm = stdnorm_4d(bb._embed_u(ids_p, mask_p), mask_p)
        else:
            assert bb.embed_quant is not None and bb.embed_out is not None
            s_e = bb.embed_quant(stdnorm_4d(bb._embed_u(ids_p, mask_p), mask_p), mask_p)[0]
            x = bb.embed_out(s_e).masked_fill(invalid, 0.0)
            for idx, blk in enumerate(bb.blocks):
                x, _, _ = blk(x, mask_p, s_in_override=(s_e if idx == 0 else None))
            u_norm = stdnorm_4d(x, mask_p)

        scaled = (u_norm / lif.theta[:, None, None, None]).masked_fill(invalid, 0.0)
        if lif.axis == "seq_L":
            valid_next = (mask_p[:, :-1] & mask_p[:, 1:]).cpu().numpy()  # [B, L-1]
            for t in range(lif.steps):
                out = lif.neuron(scaled[t].transpose(0, 1).contiguous())
                spk = out.spikes[:-1].transpose(0, 1).cpu().numpy()  # [B, L-1, C]
                res = out.post_reset[:-1].transpose(0, 1).cpu().numpy()
                fired = (spk != 0) & valid_next[:, :, None]
                for c in range(channels):
                    sel = res[:, :, c][fired[:, :, c]]
                    if sel.size:
                        per_ch[c].append(np.log1p(np.abs(sel.astype(np.float64))))
        else:
            T, B, L, C = scaled.shape
            out = lif.neuron(scaled.reshape(T, B * L, C).contiguous())
            spk = out.spikes[:-1].reshape(T - 1, B, L, C).cpu().numpy()
            res = out.post_reset[:-1].reshape(T - 1, B, L, C).cpu().numpy()
            vm_np = mask_p.cpu().numpy()[None, :, :, None]
            fired = (spk != 0) & vm_np
            for c in range(channels):
                sel = res[:, :, :, c][fired[:, :, :, c]]
                if sel.size:
                    per_ch[c].append(np.log1p(np.abs(sel.astype(np.float64))))

    merged = [np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64) for chunks in per_ch]
    all_z = np.concatenate([arr for arr in merged if arr.size])
    if all_z.size == 0:
        raise ValueError("no fired residual events collected for B3 magnitude calibration")
    pooled_q10, pooled_q90 = np.quantile(all_z, (0.1, 0.9), method="linear")
    m_vals = np.empty(channels, dtype=np.float32)
    h_vals = np.empty(channels, dtype=np.float32)
    denom = 2.0 * math.atanh(target_g)
    for c, arr in enumerate(merged):
        if arr.size >= min_channel_events:
            q10, q90 = np.quantile(arr, (0.1, 0.9), method="linear")
        else:
            q10, q90 = pooled_q10, pooled_q90
        m_vals[c] = np.float32(0.5 * (q10 + q90))
        h_vals[c] = np.float32(max((q90 - q10) / denom, min_h))
    return torch.from_numpy(m_vals), torch.from_numpy(h_vals)


def make_optimizer(model: PolarLIFLM, *, lr: float, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    """Keep weight_decay=0.0 on PTCLIF's (a, f, d) parameters and 0.01 on all other parameters."""
    lif_decay_params = []
    other_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("lif_module."):
            lif_decay_params.append(p)
        else:
            other_params.append(p)
    groups = [{"params": other_params, "weight_decay": weight_decay}]
    if lif_decay_params:
        groups.append({"params": lif_decay_params, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr)


@torch.no_grad()
def evaluate_polarlif(
    model: PolarLIFLM,
    split: ByteLMSplit,
    device: torch.device,
    *,
    max_windows: int = 0,
    collect_details: bool = True,
) -> dict:
    model.eval()
    n_win = len(split.inputs) if max_windows <= 0 else min(len(split.inputs), max_windows)
    loss_sum = 0.0
    correct = 0
    cnt = 0

    site_acc: dict[str, list[float]] = {}
    lif_acc = {
        "events": 0.0,
        "pos_events": 0.0,
        "neg_events": 0.0,
        "denom": 0.0,
        "surr_active_cnt": 0.0,
        "over_dead_cnt": 0.0,
        "res_abs_sum": 0.0,
        "res_zero_cnt": 0.0,
        "res_cnt": 0.0,
    }
    lif_slot_events: list[float] | None = None
    lif_slot_denom: list[float] | None = None
    lif_snapshot: dict = {}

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

        if collect_details and stats is not None:
            add_site("E", stats["embed"])
            add_site("D", stats["deep"])
            for bst in stats["blocks"]:
                for k, v in bst.items():
                    add_site(k, v)
            ld = stats.get("lif")
            if ld is not None:
                for k in lif_acc:
                    lif_acc[k] += ld[k]
                se = ld["slot_events"]
                sd = ld["slot_denom"]
                if lif_slot_events is None:
                    lif_slot_events = list(se)
                    lif_slot_denom = list(sd)
                else:
                    assert lif_slot_denom is not None
                    for i in range(len(se)):
                        lif_slot_events[i] += se[i]
                        lif_slot_denom[i] += sd[i]
                lif_snapshot = {
                    "theta": ld["theta"],
                    "theta_per_slot": ld["theta_per_slot"],
                    "beta_0_mean": ld["beta_0_mean"],
                    "beta_pos_mean": ld["beta_pos_mean"],
                    "beta_neg_mean": ld["beta_neg_mean"],
                    "beta_diff_mean": ld["beta_diff_mean"],
                    "beta_diff_max": ld["beta_diff_max"],
                }

    nll = loss_sum / max(cnt, 1)
    sites_out = {
        k: {"rate": ev / max(den, 1.0), "neg_share": (ng / ev) if ev > 0 else 0.0}
        for k, (ev, ng, den) in sorted(site_acc.items())
    }
    lif_out = None
    if lif_snapshot:
        den = max(lif_acc["denom"], 1.0)
        ev = lif_acc["events"]
        rc = max(lif_acc["res_cnt"], 1.0)
        lif_out = {
            "site": model.lif_site,
            "axis": model.lif_axis,
            "variant": model.lif_variant,
            "rate": ev / den,
            "slot_rates": (
                [e / max(d, 1.0) for e, d in zip(lif_slot_events, lif_slot_denom)]
                if lif_slot_events is not None and lif_slot_denom is not None
                else []
            ),
            "neg_share": (lif_acc["neg_events"] / ev) if ev > 0 else 0.0,
            "pos_events": int(lif_acc["pos_events"]),
            "neg_events": int(lif_acc["neg_events"]),
            "surr_active_frac": lif_acc["surr_active_cnt"] / den,
            "over_dead_frac": lif_acc["over_dead_cnt"] / den,
            "abs_residual_fired_mean": lif_acc["res_abs_sum"] / rc,
            "zero_residual_fired_frac": lif_acc["res_zero_cnt"] / rc,
            **lif_snapshot,
        }
    return {
        "n_windows": n_win,
        "n_targets": cnt,
        "nll": nll,
        "bpb": nll / math.log(2.0),
        "ppl": math.exp(min(nll, 20.0)),
        "acc": correct / max(cnt, 1),
        "sites": sites_out,
        "lif_diag": lif_out,
    }


def get_lif_arm_configs(arm_set: str) -> list[dict]:
    if arm_set == "lif_d_ladder":
        return [
            {"name": "lif:stateless", "lif_site": "none", "lif_variant": "stateless"},
            {"name": "lif:D_shared", "lif_site": "D", "lif_variant": "shared"},
            {"name": "lif:D_event", "lif_site": "D", "lif_variant": "event"},
            {"name": "lif:D_polarity", "lif_site": "D", "lif_variant": "polarity"},
        ]
    if arm_set == "lif_d_full":
        return [
            {"name": "lif:stateless", "lif_site": "none", "lif_variant": "stateless"},
            {"name": "lif:D_shared", "lif_site": "D", "lif_variant": "shared"},
            {"name": "lif:D_event", "lif_site": "D", "lif_variant": "event"},
            {"name": "lif:D_magcal", "lif_site": "D", "lif_variant": "magnitude_calibrated"},
            {"name": "lif:D_polarity", "lif_site": "D", "lif_variant": "polarity"},
        ]
    if arm_set == "lif_e_ladder":
        return [
            {"name": "lif:stateless", "lif_site": "none", "lif_variant": "stateless"},
            {"name": "lif:E_shared", "lif_site": "E", "lif_variant": "shared"},
            {"name": "lif:E_event", "lif_site": "E", "lif_variant": "event"},
            {"name": "lif:E_polarity", "lif_site": "E", "lif_variant": "polarity"},
        ]
    if arm_set == "lif_e_full":
        return [
            {"name": "lif:stateless", "lif_site": "none", "lif_variant": "stateless"},
            {"name": "lif:E_shared", "lif_site": "E", "lif_variant": "shared"},
            {"name": "lif:E_event", "lif_site": "E", "lif_variant": "event"},
            {"name": "lif:E_magcal", "lif_site": "E", "lif_variant": "magnitude_calibrated"},
            {"name": "lif:E_polarity", "lif_site": "E", "lif_variant": "polarity"},
        ]
    if arm_set == "t4_core5":
        return [
            {
                "name": "T4:BBBB",
                "lif_site": "none",
                "lif_variant": "stateless",
                "embed_mode": "binary",
                "in_mode": "binary",
                "qk_mode": "binary",
                "v_mode": "binary",
                "ffn_mode": "binary",
                "deep_mode": "binary",
            },
            {"name": "T4:S-QK", "lif_site": "none", "lif_variant": "stateless"},
            {"name": "T4:E_seq_shared", "lif_site": "E", "lif_axis": "seq_L", "lif_variant": "shared"},
            {"name": "T4:E_slot_shared", "lif_site": "E", "lif_axis": "slot_T", "lif_variant": "shared"},
            {"name": "T4:E_slot_polarity", "lif_site": "E", "lif_axis": "slot_T", "lif_variant": "polarity"},
        ]
    if arm_set == "t4_supp":
        return [
            {
                "name": "T4:P-M-all-noQK",
                "lif_site": "none",
                "lif_variant": "stateless",
                "embed_mode": "magnitude",
                "in_mode": "magnitude",
                "qk_mode": "binary",
                "v_mode": "magnitude",
                "ffn_mode": "magnitude",
                "deep_mode": "magnitude",
            },
            {
                "name": "T4:SSSS",
                "lif_site": "none",
                "lif_variant": "stateless",
                "qk_mode": "signed",
            },
            {"name": "T4:E_slot_event", "lif_site": "E", "lif_axis": "slot_T", "lif_variant": "event"},
            {"name": "T4:E_slot_magcal", "lif_site": "E", "lif_axis": "slot_T", "lif_variant": "magnitude_calibrated"},
            {"name": "T4:E_seq_polarity", "lif_site": "E", "lif_axis": "seq_L", "lif_variant": "polarity"},
        ]
    raise ValueError(f"unknown arm_set: {arm_set!r}")


def run_lif_arm(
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
    gate_calibration: tuple[Tensor, Tensor] | None = None,
    data_test: ByteLMSplit | None = None,
) -> tuple[dict, PolarLIFLM]:
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = PolarLIFLM(
        lif_site=cfg["lif_site"],
        lif_variant=cfg["lif_variant"],
        lif_axis=cfg.get("lif_axis", "seq_L"),
        gate_calibration=gate_calibration,
        embed_mode=cfg.get("embed_mode", "signed"),
        in_mode=cfg.get("in_mode", "signed"),
        qk_mode=cfg.get("qk_mode", "binary"),
        v_mode=cfg.get("v_mode", "signed"),
        ffn_mode=cfg.get("ffn_mode", "signed"),
        deep_mode=cfg.get("deep_mode", "signed"),
        seed=seed,
        n_layers=n_layers,
        steps=steps_T,
    ).to(device)
    model.calibrate(data_train, max_windows=min(CALIB_WINDOWS, calib_windows))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = make_optimizer(model, lr=lr, weight_decay=0.01)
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
            ev = evaluate_polarlif(model, data_val, device, max_windows=val_windows, collect_details=False)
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

    val = evaluate_polarlif(model, data_val, device, max_windows=val_windows, collect_details=True)
    heldout = (
        evaluate_polarlif(model, data_test, device, max_windows=0, collect_details=True)
        if data_test is not None
        else None
    )
    elapsed = time.perf_counter() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0.0
    )
    rec = {
        "name": cfg["name"],
        "lif_site": cfg["lif_site"],
        "lif_axis": cfg.get("lif_axis", "seq_L") if cfg["lif_site"] != "none" else "none",
        "lif_variant": cfg["lif_variant"],
        "seed": seed,
        "steps_T": steps_T,
        "n_layers": n_layers,
        "max_steps": max_steps,
        "best_step": best_step,
        "params": n_params,
        "peak_vram_mb": peak_vram_mb,
        "train_loss_last": train_loss_last,
        "grad_norm_last": grad_norm_last,
        "history": history,
        "val": val,
        "heldout_test": heldout,
        "elapsed_seconds": elapsed,
    }
    return rec, model


def main() -> None:
    parser = argparse.ArgumentParser(description="PolarLIF integration on Route 1 All-Spiking Causal Byte LM")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("PolarAttention/results/pa-polarlif-smoke"))
    parser.add_argument(
        "--arm-set",
        choices=("lif_d_ladder", "lif_d_full", "lif_e_ladder", "lif_e_full", "t4_core5", "t4_supp"),
        default="lif_d_ladder",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps-T", type=int, default=1)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--val-windows", type=int, default=256)
    parser.add_argument("--calib-windows", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--rate-lambda", type=float, default=0.50)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    data: E1Data = prepare_corpus(args.data_dir, load_test=args.eval_test)
    arms = get_lif_arm_configs(args.arm_set)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    units_dir = args.output_dir / f"units_{args.arm_set}_T{args.steps_T}_L{args.n_layers}_s{args.max_steps}"
    units_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    t_all = time.perf_counter()

    for seed in args.seeds:
        event_gate_cal: tuple[Tensor, Tensor] | None = None
        for cfg in arms:
            unit_path = units_dir / f"seed{seed}_{_safe_arm_filename(cfg['name'])}.json"
            if unit_path.exists():
                rec = json.loads(unit_path.read_text(encoding="utf-8"))
                has_test = (not args.eval_test) or (rec.get("heldout_test") is not None)
                has_cal = (cfg["lif_variant"] != "event") or ("event_b3_calibration" in rec)
                if has_test and has_cal:
                    if cfg["lif_variant"] == "event":
                        cal = rec["event_b3_calibration"]
                        event_gate_cal = (
                            torch.tensor(cal["m"], dtype=torch.float32),
                            torch.tensor(cal["h"], dtype=torch.float32),
                        )
                    results.append(rec)
                    print(
                        f"[seed {seed}] {cfg['name']:<15} [cached] "
                        f"val_nll={rec['val']['nll']:.4f} acc={rec['val']['acc']*100:5.2f}%",
                        flush=True,
                    )
                    continue

            cal_arg = None
            if cfg["lif_variant"] == "magnitude_calibrated":
                if event_gate_cal is None:
                    raise RuntimeError("lif:D_event must run before lif:D_magcal to supply B3 calibration")
                cal_arg = event_gate_cal

            rec, trained_model = run_lif_arm(
                cfg,
                data.train,
                data.internal_val,
                seed=seed,
                steps_T=args.steps_T,
                n_layers=args.n_layers,
                max_steps=args.max_steps,
                eval_every=args.eval_every,
                val_windows=args.val_windows,
                calib_windows=args.calib_windows,
                lr=args.lr,
                rate_lambda=args.rate_lambda,
                device=device,
                gate_calibration=cal_arg,
                data_test=(data.heldout_test if args.eval_test else None),
            )
            if cfg["lif_variant"] == "event":
                event_gate_cal = calibrate_magnitude_from_event_model(
                    trained_model, data.train, device, max_windows=min(CALIB_WINDOWS, args.calib_windows)
                )
                rec["event_b3_calibration"] = {
                    "m": [float(v) for v in event_gate_cal[0].tolist()],
                    "h": [float(v) for v in event_gate_cal[1].tolist()],
                }
                rec["event_b3_calibration_summary"] = {
                    "m_mean": float(event_gate_cal[0].mean().item()),
                    "h_mean": float(event_gate_cal[1].mean().item()),
                    "h_min": float(event_gate_cal[1].min().item()),
                }

            _atomic_write_json(unit_path, rec)
            results.append(rec)

            val = rec["val"]
            lif_d = val.get("lif_diag")
            extra = ""
            if lif_d is not None:
                sr = ",".join(f"{r:.2f}" for r in lif_d.get("slot_rates", []))
                slot_part = f" slots=[{sr}]" if len(lif_d.get("slot_rates", [])) > 1 else ""
                extra = (
                    f" | lif_r={lif_d['rate']:.3f}{slot_part} neg={lif_d['neg_share']*100:4.1f}% "
                    f"surr={lif_d['surr_active_frac']*100:4.1f}% res={lif_d['abs_residual_fired_mean']:.3f} "
                    f"b0={lif_d['beta_0_mean']:.3f} b+={lif_d['beta_pos_mean']:.3f} "
                    f"b-={lif_d['beta_neg_mean']:.3f} |db|={lif_d['beta_diff_mean']:.4f}"
                )
            test_str = ""
            if rec["heldout_test"] is not None:
                ht = rec["heldout_test"]
                test_str = f" | TEST nll={ht['nll']:.4f} acc={ht['acc']*100:5.2f}%"
            vram_s = f" vram={rec['peak_vram_mb']:.0f}MB" if rec.get("peak_vram_mb", 0.0) > 0 else ""
            print(
                f"[seed {seed}] {cfg['name']:<18} params={rec['params']:>7} "
                f"val_nll={val['nll']:.4f} ppl={val['ppl']:6.2f} acc={val['acc']*100:5.2f}%"
                f"{test_str}{extra} ({rec['elapsed_seconds']:.1f}s{vram_s})",
                flush=True,
            )

    summary = {
        "version": VERSION,
        "arm_set": args.arm_set,
        "seeds": args.seeds,
        "steps_T": args.steps_T,
        "n_layers": args.n_layers,
        "max_steps": args.max_steps,
        "eval_test": args.eval_test,
        "device": str(device),
        "total_elapsed_seconds": time.perf_counter() - t_all,
        "results": results,
    }
    seed_tag = "-".join(str(s) for s in args.seeds)
    out_path = args.output_dir / f"summary_{args.arm_set}_T{args.steps_T}_L{args.n_layers}_s{args.max_steps}_seeds{seed_tag}.json"
    _atomic_write_json(out_path, summary)
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\nSaved: {out_path}\nSHA-256: {digest}", flush=True)


if __name__ == "__main__":
    main()
