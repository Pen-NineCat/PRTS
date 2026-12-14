"""Standalone PolarLIF v3 integration into Route 1 All-Spiking Causal Byte LM (Site E focus).

Zero modification to frozen v1/v2 files (``PolarLIF/ptc_lif/neuron.py``, ``neuron_v2.py``,
``allspike_lm.py``, ``polarlif_lm.py``, ``polarlif_v2_lm.py``).

Plugs ``ptc_lif.neuron_v3.PolarLIFV3`` (with synchronized ``signed_event`` rate regularization)
into site ``E`` (or optional ``D`` / ``ED`` / ``RES`` / ``B{k}_in`` and optional per-layer
``qk_modes``) to cleanly isolate:
  1. Surrogate gradient replacement: ``tri_raw`` (v2 baseline) -> ``atan`` / ``fast_sigmoid``
     (eliminating the ``[-0.5, +0.5]`` zero-gradient watershed and normalizing area to ``1.0``).
  2. Reset decoupling: ``soft`` (v2 baseline) -> ``none`` (reset-free continuous soft-clamped
     state ``H_t = f_beta(H_{t-1}) + I_t`` with strict ternary spiking readout).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("PolarLIF", "PolarEncoder"):
    _p = str(_REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ptc_lif.neuron_v3 import (  # noqa: E402
    PolarLIFV3,
    V3_RESETS,
    V3_SURROGATES,
    V3_VARIANTS,
    signed_event,
    surrogate_spike_grad,
)

from .allspike_lm import (  # noqa: E402
    AllSpikeLM,
    DEFAULT_DATA_DIR,
    UnitRMSQuantizer,
    _RATE_TARGET,
    _atomic_write_json,
    _code_audit,
    _rate_loss_4d,
    _safe_arm_filename,
    stdnorm_4d,
)
from .attention import _inverse_softplus, check_mask  # noqa: E402
from .e1_lm import BATCH_SIZE, CALIB_WINDOWS, ByteLMSplit, E1Data, prepare_corpus  # noqa: E402
from .polarlif_lm import _LIF_AXES, _MIN_INITIAL_THETA, _MIN_THETA  # noqa: E402
from .polarlif_v2_lm import _MIN_KNEE, _V2_SITES, _parse_single_block_site  # noqa: E402

VERSION = "pa-polarlif-v3-lm-v1"


class PolarLIFV3Site(nn.Module):
    """Causal sequence-axis (``seq_L``) or slot-axis (``slot_T``) wrapper around ``PolarLIFV3``."""

    def __init__(
        self,
        channels: int,
        steps: int,
        variant: str = "magnitude_pwl",
        *,
        axis: str = "seq_L",
        reset: str = "none",
        surrogate: str = "atan",
        surr_alpha: float = 2.0,
        knee_m: float | Tensor = 0.5,
        init_theta: float = 1.5,
    ) -> None:
        super().__init__()
        if variant not in V3_VARIANTS:
            raise ValueError(f"unknown PolarLIFV3 variant: {variant!r}")
        if axis not in _LIF_AXES:
            raise ValueError(f"unknown axis: {axis!r}")
        if reset not in V3_RESETS:
            raise ValueError(f"unknown reset: {reset!r}")
        if surrogate not in V3_SURROGATES:
            raise ValueError(f"unknown surrogate: {surrogate!r}")
        if steps < 1:
            raise ValueError("steps must be >= 1")
        if axis == "slot_T" and steps < 2:
            raise ValueError("slot_T requires steps >= 2")

        self.channels = channels
        self.steps = steps
        self.variant = variant
        self.axis = axis
        self.reset = reset
        self.surrogate = surrogate
        self.surr_alpha = float(surr_alpha)
        self.rho = nn.Parameter(_inverse_softplus(torch.full((steps,), init_theta - _MIN_THETA)))
        self.neuron = PolarLIFV3(
            channels,
            variant=variant,
            reset=reset,
            surrogate=surrogate,
            surr_alpha=surr_alpha,
            knee_m=knee_m,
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
        scaled = (u_norm / self.theta[:, None, None, None]).masked_fill(invalid, 0.0)

        if self.axis == "seq_L":
            curr = scaled.permute(2, 0, 1, 3).reshape(L, T * B, C).contiguous()
            out = self.neuron(curr)
            spikes = out.spikes.reshape(L, T, B, C).permute(1, 2, 0, 3).masked_fill(invalid, 0.0)
            pre_reset = out.pre_reset.reshape(L, T, B, C).permute(1, 2, 0, 3)
            post_reset = out.post_reset.reshape(L, T, B, C).permute(1, 2, 0, 3) if diagnostics else None
        else:
            curr = scaled.reshape(T, B * L, C).contiguous()
            out = self.neuron(curr)
            spikes = out.spikes.reshape(T, B, L, C).masked_fill(invalid, 0.0)
            pre_reset = out.pre_reset.reshape(T, B, L, C)
            post_reset = out.post_reset.reshape(T, B, L, C) if diagnostics else None

        events = signed_event(pre_reset, surrogate=self.surrogate, alpha=self.surr_alpha).masked_fill(invalid, 0.0)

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
        slot_events = [float(((spikes[t] != 0) & valid[t]).sum().item()) for t in range(self.steps)]
        slot_denom = [float(valid[t].sum().item()) for t in range(self.steps)]

        abs_u = pre_reset.abs()
        surr_g = surrogate_spike_grad(pre_reset, surrogate=self.surrogate, alpha=self.surr_alpha)
        surr_zero_cnt = float(((surr_g == 0.0) & valid).sum().item())
        surr_grad_sum = float(surr_g[valid].double().sum().item()) if valid.any() else 0.0
        mid_mask = (abs_u < 0.5) & valid
        mid_band_cnt = float(mid_mask.sum().item())
        mid_band_grad_sum = float(surr_g[mid_mask].double().sum().item()) if mid_mask.any() else 0.0
        surr_active_tri = float(((abs_u >= 0.5) & (abs_u <= 1.5) & valid).sum().item())

        if self.axis == "seq_L" and spikes.shape[2] >= 2:
            v_next = (valid_mask[:, :-1] & valid_mask[:, 1:])[None, :, :].expand(self.steps, -1, -1)
            carry = post_reset[:, :, :-1, :][v_next]
        elif self.axis == "slot_T" and spikes.shape[0] >= 2:
            v_next = valid_mask[None, :, :].expand(self.steps - 1, -1, -1)
            carry = post_reset[:-1][v_next]
        else:
            carry = post_reset.new_empty((0, self.channels))

        carry_cnt = float(carry.numel())
        carry_pos_cnt = float((carry > 0).sum().item()) if carry.numel() else 0.0
        knee = self.neuron.knee_m.to(device=carry.device, dtype=carry.dtype) if self.neuron.knee_m is not None else 0.5
        carry_abs = carry.abs()
        carry_outer_cnt = float((carry_abs > knee).sum().item()) if carry.numel() else 0.0
        carry_abs_sum = float(carry_abs.double().sum().item()) if carry.numel() else 0.0
        carry_abs_max = float(carry_abs.max().item()) if carry.numel() else 0.0

        b1, b2 = self.neuron.branch_retentions(dtype=torch.float32)
        b_diff = (b1 - b2).abs()
        base.update(
            {
                "pos_events": float(pos_fired.sum().item()),
                "neg_events": float(neg_fired.sum().item()),
                "slot_events": slot_events,
                "slot_denom": slot_denom,
                "surr_active_tri_cnt": surr_active_tri,
                "surr_zero_cnt": surr_zero_cnt,
                "surr_grad_sum": surr_grad_sum,
                "mid_band_cnt": mid_band_cnt,
                "mid_band_grad_sum": mid_band_grad_sum,
                "carry_cnt": carry_cnt,
                "carry_pos_cnt": carry_pos_cnt,
                "carry_outer_cnt": carry_outer_cnt,
                "carry_abs_sum": carry_abs_sum,
                "carry_abs_max": carry_abs_max,
                "theta": float(self.theta.mean().item()),
                "beta_1_mean": float(b1.mean().item()),
                "beta_2_mean": float(b2.mean().item()),
                "beta_diff_mean": float(b_diff.mean().item()),
                "beta_diff_max": float(b_diff.max().item()),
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
        """Per-slot 1D bisection on the exact PolarLIFV3 recurrence so every slot starts at ``target_rate``."""
        thetas = [1.5] * self.steps

        if self.axis == "seq_L":
            for t in range(self.steps):

                def eval_rate_seq(theta_val: float, slot: int = t) -> float:
                    ev, den = 0.0, 0.0
                    inv_theta = 1.0 / theta_val
                    for u_norm, mask in u_batches:
                        invalid = ~mask[:, :, None]
                        scaled_t = (u_norm[slot] * inv_theta).masked_fill(invalid, 0.0)
                        s = self.neuron.forward_spikes(scaled_t.transpose(0, 1).contiguous()).transpose(0, 1)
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
            for t in range(self.steps):

                def eval_rate_slot(theta_val: float, slot: int = t) -> float:
                    ev, den = 0.0, 0.0
                    prefix_thetas = torch.tensor(
                        [*thetas[:slot], theta_val],
                        dtype=u_batches[0][0].dtype,
                        device=u_batches[0][0].device,
                    )
                    for u_norm, mask in u_batches:
                        B, L, C = u_norm.shape[1], u_norm.shape[2], u_norm.shape[3]
                        invalid = ~mask[None, :, :, None]
                        scaled_pref = (u_norm[: slot + 1] / prefix_thetas[:, None, None, None]).masked_fill(invalid, 0.0)
                        s_t = self.neuron.forward_spikes(scaled_pref.reshape(slot + 1, B * L, C).contiguous())[slot].reshape(B, L, C)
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

    @torch.no_grad()
    def calibrate_knee_m(self, u_batches: list[tuple[Tensor, Tensor]]) -> Tensor | None:
        """Calibrate per-channel median |V_carry| on unlabeled calibration windows for ``magnitude_pwl``."""
        if self.neuron.knee_m is None:
            return None
        chunks: list[Tensor] = []
        for u_norm, mask in u_batches:
            invalid = ~mask[None, :, :, None]
            T, B, L, C = u_norm.shape
            scaled = (u_norm / self.theta[:, None, None, None]).masked_fill(invalid, 0.0)
            if self.axis == "seq_L":
                curr = scaled.permute(2, 0, 1, 3).reshape(L, T * B, C).contiguous()
                out = self.neuron(curr)
                post = out.post_reset.reshape(L, T, B, C).permute(1, 2, 0, 3)
                if L >= 2:
                    v_next = (mask[:, :-1] & mask[:, 1:])[None, :, :].expand(T, -1, -1)
                    chunks.append(post[:, :, :-1, :][v_next].abs().float().cpu())
            else:
                curr = scaled.reshape(T, B * L, C).contiguous()
                out = self.neuron(curr)
                post = out.post_reset.reshape(T, B, L, C)
                if T >= 2:
                    v_next = mask[None, :, :].expand(T - 1, -1, -1)
                    chunks.append(post[:-1][v_next].abs().float().cpu())
        if not chunks:
            return None
        all_abs = torch.cat(chunks, dim=0)
        med = torch.quantile(all_abs, 0.5, dim=0).clamp(min=_MIN_KNEE)
        self.neuron.knee_m.copy_(med.to(device=self.neuron.knee_m.device, dtype=self.neuron.knee_m.dtype))
        return med


class PolarLIFV3LM(nn.Module):
    """Route 1 All-Spiking Causal LM with ``PolarLIFV3`` on site ``E`` (or configurable sites)."""

    def __init__(
        self,
        *,
        lif_site: str = "E",
        lif_variant: str = "magnitude_pwl",
        lif_axis: str = "seq_L",
        lif_reset: str = "none",
        lif_surrogate: str = "atan",
        surr_alpha: float = 2.0,
        knee_m: float = 0.5,
        seed: int = 0,
        n_layers: int = 2,
        steps: int = 1,
        width: int = 128,
        heads: int = 4,
        ff_width: int = 256,
        mapping: str = "exp2_intshift",
        qk_modes: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        super().__init__()
        single_blk_idx = _parse_single_block_site(lif_site, n_layers)
        if lif_site not in _V2_SITES and single_blk_idx is None:
            raise ValueError(f"lif_site must be in {_V2_SITES} or 'B{{k}}_in', got {lif_site!r}")
        if lif_site != "none" and lif_variant not in V3_VARIANTS:
            raise ValueError(f"unknown PolarLIFV3 variant: {lif_variant!r}")
        if lif_site != "none" and lif_axis not in _LIF_AXES:
            raise ValueError(f"unknown lif_axis: {lif_axis!r}")
        if qk_modes is not None:
            if len(qk_modes) != n_layers:
                raise ValueError(f"qk_modes length ({len(qk_modes)}) must match n_layers ({n_layers})")
            for m in qk_modes:
                if m not in ("binary", "signed", "magnitude"):
                    raise ValueError(f"unsupported per-layer qk_mode: {m!r}")

        self.lif_site = lif_site
        self.lif_variant = lif_variant if lif_site != "none" else "stateless"
        self.lif_axis = lif_axis if lif_site != "none" else "none"
        self.lif_reset = lif_reset if lif_site != "none" else "none"
        self.lif_surrogate = lif_surrogate if lif_site != "none" else "none"
        self.surr_alpha = float(surr_alpha)
        self.qk_modes = tuple(qk_modes) if qk_modes is not None else ("binary",) * n_layers

        torch.manual_seed(seed)
        self.backbone = AllSpikeLM(
            continuous_ref=False,
            embed_mode="signed",
            in_mode="signed",
            qk_mode="binary",
            v_mode="signed",
            ffn_mode="signed",
            deep_mode="signed",
            mapping=mapping,
            n_layers=n_layers,
            steps=steps,
            width=width,
            heads=heads,
            ff_width=ff_width,
        )
        self.vocab_size = self.backbone.vocab_size
        if qk_modes is not None:
            for blk, mode in zip(self.backbone.blocks, self.qk_modes):
                if blk.attn.qk_mode != mode:
                    blk.attn.qk_mode = mode
                    blk.attn.q_quant = UnitRMSQuantizer((steps, heads), mode)
                    blk.attn.k_quant = UnitRMSQuantizer((steps, heads), mode)

        self.lif_e: PolarLIFV3Site | None = None
        self.lif_d: PolarLIFV3Site | None = None
        self.lif_blocks = nn.ModuleDict()

        def _make_site() -> PolarLIFV3Site:
            return PolarLIFV3Site(
                width,
                steps,
                variant=lif_variant,
                axis=lif_axis,
                reset=lif_reset,
                surrogate=lif_surrogate,
                surr_alpha=surr_alpha,
                knee_m=knee_m,
            )

        if lif_site in ("E", "ED", "RES"):
            self.backbone.embed_quant = None
            self.lif_e = _make_site()
        if lif_site == "RES":
            for idx, blk in enumerate(self.backbone.blocks):
                if idx >= 1:
                    blk.in_quant = None
                    self.lif_blocks[f"B{idx}_in"] = _make_site()
        elif single_blk_idx is not None:
            self.backbone.blocks[single_blk_idx].in_quant = None
            self.lif_blocks[f"B{single_blk_idx}_in"] = _make_site()
        if lif_site in ("D", "ED", "RES"):
            self.backbone.deep_quant = None
            self.lif_d = _make_site()

    def iter_lif_sites(self) -> list[tuple[str, PolarLIFV3Site]]:
        out: list[tuple[str, PolarLIFV3Site]] = []
        if self.lif_e is not None:
            out.append(("E", self.lif_e))
        for key, mod in self.lif_blocks.items():
            assert isinstance(mod, PolarLIFV3Site)
            out.append((key, mod))
        if self.lif_d is not None:
            out.append(("D", self.lif_d))
        return out

    def forward(self, ids: Tensor, valid_mask: Tensor, *, details: bool = False):
        if self.lif_site == "none":
            return self.backbone(ids, valid_mask, details=details)

        bb = self.backbone
        assert bb.embed_out is not None
        orig_len = ids.shape[1]
        ids_p, mask_p = bb._pad_to_width(ids, valid_mask)
        check_mask(mask_p, ids_p.shape[0], ids_p.shape[1], ids_p.device)
        invalid = ~mask_p[None, :, :, None]

        u_emb = bb._embed_u(ids_p, mask_p)
        rate_terms: list[Tensor] = []
        audit_blocks: list[dict] = []
        lif_diags: dict[str, dict] = {}

        if self.lif_e is not None:
            s_e, e_ev, diag_e = self.lif_e(stdnorm_4d(u_emb, mask_p), mask_p, diagnostics=details)
            if details and diag_e is not None:
                lif_diags["E"] = diag_e
        else:
            assert bb.embed_quant is not None
            s_e, e_ev, _ = bb.embed_quant(stdnorm_4d(u_emb, mask_p), mask_p, diagnostics=False)
        rate_terms.append(_rate_loss_4d(e_ev, mask_p))
        audit_embed = _code_audit(s_e, mask_p) if details else None

        x = bb.embed_out(s_e).masked_fill(invalid, 0.0)
        for idx, blk in enumerate(bb.blocks):
            bkey = f"B{idx}_in"
            if idx == 0:
                s_override = s_e
            elif bkey in self.lif_blocks:
                lif_b = self.lif_blocks[bkey]
                assert isinstance(lif_b, PolarLIFV3Site)
                s_override, b_ev, diag_b = lif_b(stdnorm_4d(x, mask_p), mask_p, diagnostics=details)
                rate_terms.append(_rate_loss_4d(b_ev, mask_p))
                if details and diag_b is not None:
                    lif_diags[bkey] = diag_b
            else:
                s_override = None
            x, brl, bst = blk(x, mask_p, s_in_override=s_override, diagnostics=details)
            rate_terms.append(brl)
            if details and bst is not None:
                if bkey in lif_diags:
                    bst = dict(bst)
                    bst["in"] = _code_audit(s_override, mask_p)
                audit_blocks.append(bst)

        if self.lif_d is not None:
            deep, d_ev, diag_d = self.lif_d(stdnorm_4d(x, mask_p), mask_p, diagnostics=details)
            if details and diag_d is not None:
                lif_diags["D"] = diag_d
        else:
            assert bb.deep_quant is not None
            deep, d_ev, _ = bb.deep_quant(stdnorm_4d(x, mask_p), mask_p, diagnostics=False)
        rate_terms.append(_rate_loss_4d(d_ev, mask_p))
        audit_deep = _code_audit(deep, mask_p) if details else None

        rate_loss = sum(rate_terms)
        logits = bb.lm_head(deep.permute(1, 2, 0, 3).flatten(2))[:, :orig_len, :]
        if details:
            return logits, rate_loss, {
                "embed": audit_embed,
                "blocks": audit_blocks,
                "deep": audit_deep,
                "lif_sites": lif_diags,
            }
        return logits, rate_loss

    @torch.no_grad()
    def calibrate(self, split: ByteLMSplit, *, max_windows: int = CALIB_WINDOWS, batch_size: int = BATCH_SIZE) -> None:
        if self.lif_site == "none":
            self.backbone.calibrate(split, max_windows=max_windows, batch_size=batch_size)
            return

        self.eval()
        bb = self.backbone
        assert bb.embed_out is not None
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
            if self.lif_e is not None:
                s_e = self.lif_e(u_e, mask_p)[0]
            else:
                assert bb.embed_quant is not None
                s_e = bb.embed_quant(u_e, mask_p)[0]
            x = bb.embed_out(s_e).masked_fill(invalid, 0.0)
            for idx in range(stop_idx):
                bkey = f"B{idx}_in"
                if idx == 0:
                    s_ov = s_e
                elif bkey in self.lif_blocks:
                    lif_b = self.lif_blocks[bkey]
                    assert isinstance(lif_b, PolarLIFV3Site)
                    s_ov = lif_b(stdnorm_4d(x, mask_p), mask_p)[0]
                else:
                    s_ov = None
                x, _, _ = bb.blocks[idx](x, mask_p, s_in_override=s_ov)
            return x, s_e

        if self.lif_e is not None:
            u_list = [(stdnorm_4d(bb._embed_u(ids_p, mask_p), mask_p), mask_p) for ids_p, mask_p in iter_batches()]
            self.lif_e.calibrate_theta(u_list)
            self.lif_e.calibrate_knee_m(u_list)
        else:
            assert bb.embed_quant is not None
            emb_vals = [collect_4d(stdnorm_4d(bb._embed_u(ids_p, mask_p), mask_p), mask_p) for ids_p, mask_p in iter_batches()]
            bb.embed_quant.fit_values(pack_4d(emb_vals))

        for b_idx, blk in enumerate(bb.blocks):
            bkey = f"B{b_idx}_in"
            if bkey in self.lif_blocks:
                lif_b = self.lif_blocks[bkey]
                assert isinstance(lif_b, PolarLIFV3Site)
                u_list = [(stdnorm_4d(run_prefix(ip, mp, b_idx)[0], mp), mp) for ip, mp in iter_batches()]
                lif_b.calibrate_theta(u_list)
                lif_b.calibrate_knee_m(u_list)
            elif blk.in_quant is not None:
                in_vals = [collect_4d(stdnorm_4d(run_prefix(ip, mp, b_idx)[0], mp), mp) for ip, mp in iter_batches()]
                blk.in_quant.fit_values(pack_4d(in_vals))

            qv, kv, vv = [], [], []
            for ip, mp in iter_batches():
                x, s_e = run_prefix(ip, mp, b_idx)
                if b_idx == 0:
                    s_in = s_e
                elif bkey in self.lif_blocks:
                    s_in = self.lif_blocks[bkey](stdnorm_4d(x, mp), mp)[0]
                else:
                    assert blk.in_quant is not None
                    s_in = blk.in_quant(stdnorm_4d(x, mp), mp)[0]
                uq, uk, uv = blk.attn.project_pre(s_in, mp)
                qv.append(collect_5d(uq, mp))
                kv.append(collect_5d(uk, mp))
                vv.append(collect_5d(uv, mp))
            blk.attn.q_quant.fit_values(pack_5d(qv))
            blk.attn.k_quant.fit_values(pack_5d(kv))
            blk.attn.v_quant.fit_values(pack_5d(vv))

            f1_vals, f2_vals = [], []
            for ip, mp in iter_batches():
                x, s_e = run_prefix(ip, mp, b_idx)
                if b_idx == 0:
                    s_in = s_e
                elif bkey in self.lif_blocks:
                    s_in = self.lif_blocks[bkey](stdnorm_4d(x, mp), mp)[0]
                else:
                    assert blk.in_quant is not None
                    s_in = blk.in_quant(stdnorm_4d(x, mp), mp)[0]
                mixed, _, _ = blk.attn(s_in, mp)
                x_mid = (x + mixed).masked_fill(~mp[None, :, :, None], 0.0)
                f1_vals.append(collect_4d(stdnorm_4d(x_mid, mp), mp))
            blk.ffn_in_quant.fit_values(pack_4d(f1_vals))

            for ip, mp in iter_batches():
                x, s_e = run_prefix(ip, mp, b_idx)
                if b_idx == 0:
                    s_in = s_e
                elif bkey in self.lif_blocks:
                    s_in = self.lif_blocks[bkey](stdnorm_4d(x, mp), mp)[0]
                else:
                    assert blk.in_quant is not None
                    s_in = blk.in_quant(stdnorm_4d(x, mp), mp)[0]
                mixed, _, _ = blk.attn(s_in, mp)
                x_mid = (x + mixed).masked_fill(~mp[None, :, :, None], 0.0)
                s_f1 = blk.ffn_in_quant(stdnorm_4d(x_mid, mp), mp)[0]
                h_ff = blk.fc1(s_f1).masked_fill(~mp[None, :, :, None], 0.0)
                f2_vals.append(collect_4d(stdnorm_4d(h_ff, mp), mp))
            blk.ffn_mid_quant.fit_values(pack_4d(f2_vals))

        if self.lif_d is not None:
            u_list = [(stdnorm_4d(run_prefix(ip, mp, len(bb.blocks))[0], mp), mp) for ip, mp in iter_batches()]
            self.lif_d.calibrate_theta(u_list)
            self.lif_d.calibrate_knee_m(u_list)
        else:
            assert bb.deep_quant is not None
            deep_vals = [collect_4d(stdnorm_4d(run_prefix(ip, mp, len(bb.blocks))[0], mp), mp) for ip, mp in iter_batches()]
            bb.deep_quant.fit_values(pack_4d(deep_vals))


def make_v3_optimizer(model: PolarLIFV3LM, *, lr: float, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    lif_params, other_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("lif_e.") or name.startswith("lif_d.") or name.startswith("lif_blocks."):
            lif_params.append(p)
        else:
            other_params.append(p)
    groups = [{"params": other_params, "weight_decay": weight_decay}]
    if lif_params:
        groups.append({"params": lif_params, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr)


@torch.no_grad()
def evaluate_v3(
    model: PolarLIFV3LM,
    split: ByteLMSplit,
    device: torch.device,
    *,
    max_windows: int = 0,
    collect_details: bool = True,
) -> dict:
    model.eval()
    n_win = len(split.inputs) if max_windows <= 0 else min(len(split.inputs), max_windows)
    loss_sum, correct, cnt = 0.0, 0, 0
    site_acc: dict[str, list[float]] = {}
    lif_acc: dict[str, dict[str, float]] = {}
    lif_snap: dict[str, dict] = {}
    layer_qk_acc: dict[int, dict[str, float]] = {}
    captured_attn: dict[int, tuple[Tensor, Tensor]] = {}
    hooks = []
    if collect_details:
        for b_idx, blk in enumerate(model.backbone.blocks):

            def _make_hook(layer_i: int):
                def _hook(_mod, _inp, out):
                    st = out[2]
                    if isinstance(st, dict) and "q_codes" in st and "k_codes" in st:
                        captured_attn[layer_i] = (st["q_codes"], st["k_codes"])

                return _hook

            hooks.append(blk.attn.register_forward_hook(_make_hook(b_idx)))

    def add_site(key: str, d: dict[str, float] | None) -> None:
        if d is None or not isinstance(d, dict) or "events" not in d:
            return
        acc = site_acc.setdefault(key, [0.0, 0.0, 0.0])
        acc[0] += d["events"]
        acc[1] += d["neg"]
        acc[2] += d["denom"]

    try:
        for start in range(0, n_win, BATCH_SIZE):
            stop = min(start + BATCH_SIZE, n_win)
            inp = split.inputs[start:stop].to(device)
            tgt = split.targets[start:stop].to(device)
            vm = split.valid_mask[start:stop].to(device)
            tm = split.target_mask[start:stop].to(device)

            captured_attn.clear()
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
                _, mask_p = model.backbone._pad_to_width(inp, vm)
                for b_idx, bst in enumerate(stats["blocks"]):
                    for k, v in bst.items():
                        add_site(k, v)
                    if b_idx in captured_attn:
                        q_c, k_c = captured_attn[b_idx]
                        lp_len = q_c.shape[3]
                        pos = torch.arange(lp_len, device=q_c.device)
                        legal_b = ((mask_p[:, :, None] & mask_p[:, None, :]) & (pos[:, None] >= pos))[None, :, None]
                        scores = q_c @ k_c.transpose(-2, -1)
                        legal_exp = legal_b.expand_as(scores)
                        lacc = layer_qk_acc.setdefault(
                            b_idx,
                            {
                                "q_ev": 0.0, "q_neg": 0.0, "q_den": 0.0,
                                "k_ev": 0.0, "k_neg": 0.0, "k_den": 0.0,
                                "neg_pairs": 0.0, "pos_pairs": 0.0, "zero_pairs": 0.0, "total_pairs": 0.0,
                            },
                        )
                        lacc["q_ev"] += bst["q"]["events"]
                        lacc["q_neg"] += bst["q"]["neg"]
                        lacc["q_den"] += bst["q"]["denom"]
                        lacc["k_ev"] += bst["k"]["events"]
                        lacc["k_neg"] += bst["k"]["neg"]
                        lacc["k_den"] += bst["k"]["denom"]
                        lacc["neg_pairs"] += float(((scores < 0) & legal_exp).sum().item())
                        lacc["pos_pairs"] += float(((scores > 0) & legal_exp).sum().item())
                        lacc["zero_pairs"] += float(((scores == 0) & legal_exp).sum().item())
                        lacc["total_pairs"] += float(legal_exp.sum().item())
                for sname, ld in stats.get("lif_sites", {}).items():
                    acc = lif_acc.setdefault(
                        sname,
                        {
                            "events": 0.0,
                            "pos_events": 0.0,
                            "neg_events": 0.0,
                            "denom": 0.0,
                            "surr_active_tri_cnt": 0.0,
                            "surr_zero_cnt": 0.0,
                            "surr_grad_sum": 0.0,
                            "mid_band_cnt": 0.0,
                            "mid_band_grad_sum": 0.0,
                            "carry_cnt": 0.0,
                            "carry_pos_cnt": 0.0,
                            "carry_outer_cnt": 0.0,
                            "carry_abs_sum": 0.0,
                            "carry_abs_max": 0.0,
                        },
                    )
                    for k in acc:
                        if k == "carry_abs_max":
                            acc[k] = max(acc[k], ld[k])
                        else:
                            acc[k] += ld[k]
                    lif_snap[sname] = {
                        "theta": ld["theta"],
                        "beta_1_mean": ld["beta_1_mean"],
                        "beta_2_mean": ld["beta_2_mean"],
                        "beta_diff_mean": ld["beta_diff_mean"],
                        "beta_diff_max": ld["beta_diff_max"],
                    }
    finally:
        for h in hooks:
            h.remove()

    nll = loss_sum / max(cnt, 1)
    sites_out = {
        k: {"rate": ev / max(den, 1.0), "neg_share": (ng / ev) if ev > 0 else 0.0}
        for k, (ev, ng, den) in sorted(site_acc.items())
    }
    lif_out = {}
    for sname, acc in sorted(lif_acc.items()):
        den = max(acc["denom"], 1.0)
        ev = acc["events"]
        cc = max(acc["carry_cnt"], 1.0)
        mc = acc["mid_band_cnt"]
        lif_out[sname] = {
            "rate": ev / den,
            "neg_share": (acc["neg_events"] / ev) if ev > 0 else 0.0,
            "surr_active_tri_frac": acc["surr_active_tri_cnt"] / den,
            "surr_zero_frac": acc["surr_zero_cnt"] / den,
            "surr_grad_mean": acc["surr_grad_sum"] / den,
            "mid_band_frac": mc / den,
            "mid_band_grad_mean": (acc["mid_band_grad_sum"] / mc) if mc > 0 else 0.0,
            "carry_pos_frac": acc["carry_pos_cnt"] / cc,
            "carry_outer_frac": acc["carry_outer_cnt"] / cc,
            "carry_abs_mean": acc["carry_abs_sum"] / cc,
            "carry_abs_max": acc["carry_abs_max"],
            **lif_snap[sname],
        }
    layer_qk_out = {}
    for b_idx, lacc in sorted(layer_qk_acc.items()):
        tp = max(lacc["total_pairs"], 1.0)
        layer_qk_out[f"L{b_idx}"] = {
            "qk_mode": model.qk_modes[b_idx],
            "q_rate": lacc["q_ev"] / max(lacc["q_den"], 1.0),
            "q_neg_share": (lacc["q_neg"] / lacc["q_ev"]) if lacc["q_ev"] > 0 else 0.0,
            "k_rate": lacc["k_ev"] / max(lacc["k_den"], 1.0),
            "k_neg_share": (lacc["k_neg"] / lacc["k_ev"]) if lacc["k_ev"] > 0 else 0.0,
            "pos_score_frac": lacc["pos_pairs"] / tp,
            "neg_score_frac": lacc["neg_pairs"] / tp,
            "zero_score_frac": lacc["zero_pairs"] / tp,
        }
    return {
        "n_windows": n_win,
        "n_targets": cnt,
        "nll": nll,
        "bpb": nll / math.log(2.0),
        "ppl": math.exp(min(nll, 20.0)),
        "acc": correct / max(cnt, 1),
        "sites": sites_out,
        "lif_sites": lif_out,
        "layer_qk": layer_qk_out,
    }


@torch.no_grad()
def evaluate_mid_replay_v3(
    model: PolarLIFV3LM,
    split: ByteLMSplit,
    device: torch.device,
    *,
    on_metrics: dict,
    max_windows: int = 0,
) -> dict | None:
    """Mean-preserving closed-loop replay (``on -> mid``): collapses ``d -> 0`` while preserving mean beta."""
    sites = model.iter_lif_sites()
    if not sites or all(site.neuron.d is None for _, site in sites):
        return None
    saved: list[tuple[PolarLIFV3Site, Tensor, Tensor]] = []
    try:
        for _, site in sites:
            if site.neuron.d is None:
                continue
            saved.append((site, site.neuron.a.detach().clone(), site.neuron.d.detach().clone()))
            b1, b2 = site.neuron.branch_retentions(dtype=torch.float64)
            b_mid = (0.5 * (b1 + b2)).clamp(1e-6, 1.0 - 1e-6)
            a_mid = torch.log(b_mid / (1.0 - b_mid)).to(device=site.neuron.a.device, dtype=site.neuron.a.dtype)
            site.neuron.a.copy_(a_mid)
            site.neuron.d.zero_()
        mid = evaluate_v3(model, split, device, max_windows=max_windows, collect_details=False)
    finally:
        for site, a_orig, d_orig in saved:
            site.neuron.a.copy_(a_orig)
            assert site.neuron.d is not None
            site.neuron.d.copy_(d_orig)
    return {
        "mid_nll": mid["nll"],
        "mid_ppl": mid["ppl"],
        "mid_acc": mid["acc"],
        "delta_nll_mid_minus_on": mid["nll"] - on_metrics["nll"],
        "delta_acc_on_minus_mid_pp": (on_metrics["acc"] - mid["acc"]) * 100.0,
    }


def get_v3_arm_configs(arm_set: str) -> list[dict]:
    if arm_set == "v3_e_smoke":
        return [
            {"name": "v2:E_mag_soft_tri", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "soft", "lif_surrogate": "tri_raw"},
            {"name": "v3:E_mag_soft_atan", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "soft", "lif_surrogate": "atan"},
            {"name": "v3:E_mag_none_atan", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "none", "lif_surrogate": "atan"},
            {"name": "v3:E_pol_none_atan", "lif_site": "E", "lif_variant": "polarity", "lif_reset": "none", "lif_surrogate": "atan"},
        ]
    if arm_set == "v3_e_ablation_mag":
        return [
            {"name": "v2:E_mag_soft_tri", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "soft", "lif_surrogate": "tri_raw"},
            {"name": "v3:E_mag_soft_atan", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "soft", "lif_surrogate": "atan"},
            {"name": "v3:E_mag_soft_fsig", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "soft", "lif_surrogate": "fast_sigmoid"},
            {"name": "v3:E_mag_none_atan", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "none", "lif_surrogate": "atan"},
            {"name": "v3:E_mag_none_fsig", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "none", "lif_surrogate": "fast_sigmoid"},
        ]
    if arm_set == "v3_e_ablation_full":
        return [
            {"name": "v2:E_mag_soft_tri", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "soft", "lif_surrogate": "tri_raw"},
            {"name": "v3:E_shr_soft_atan", "lif_site": "E", "lif_variant": "shared", "lif_reset": "soft", "lif_surrogate": "atan"},
            {"name": "v3:E_mag_soft_atan", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "soft", "lif_surrogate": "atan"},
            {"name": "v3:E_pol_soft_atan", "lif_site": "E", "lif_variant": "polarity", "lif_reset": "soft", "lif_surrogate": "atan"},
            {"name": "v3:E_shr_none_atan", "lif_site": "E", "lif_variant": "shared", "lif_reset": "none", "lif_surrogate": "atan"},
            {"name": "v3:E_mag_none_atan", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "none", "lif_surrogate": "atan"},
            {"name": "v3:E_pol_none_atan", "lif_site": "E", "lif_variant": "polarity", "lif_reset": "none", "lif_surrogate": "atan"},
        ]
    if arm_set == "v3_e_l4_ssss":
        ssss = ("signed", "signed", "signed", "signed")
        return [
            {"name": "v2:S4_mag_soft_tri", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "soft", "lif_surrogate": "tri_raw", "qk_modes": ssss},
            {"name": "v3:S4_mag_soft_atan", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "soft", "lif_surrogate": "atan", "qk_modes": ssss},
            {"name": "v3:S4_mag_none_atan", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "none", "lif_surrogate": "atan", "qk_modes": ssss},
            {"name": "v3:S4_mag_none_fsig", "lif_site": "E", "lif_variant": "magnitude_pwl", "lif_reset": "none", "lif_surrogate": "fast_sigmoid", "qk_modes": ssss},
            {"name": "v3:S4_pol_none_atan", "lif_site": "E", "lif_variant": "polarity", "lif_reset": "none", "lif_surrogate": "atan", "qk_modes": ssss},
        ]
    raise ValueError(f"unknown v3 arm_set: {arm_set!r}")


def run_v3_arm(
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
    surr_alpha: float,
    device: torch.device,
    data_test: ByteLMSplit | None = None,
    ckpt_path: Path | None = None,
) -> dict:
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = PolarLIFV3LM(
        lif_site=cfg["lif_site"],
        lif_variant=cfg["lif_variant"],
        lif_axis=cfg.get("lif_axis", "seq_L"),
        lif_reset=cfg["lif_reset"],
        lif_surrogate=cfg["lif_surrogate"],
        surr_alpha=cfg.get("surr_alpha", surr_alpha),
        seed=seed,
        n_layers=n_layers,
        steps=steps_T,
        qk_modes=cfg.get("qk_modes"),
    ).to(device)
    model.calibrate(data_train, max_windows=min(CALIB_WINDOWS, calib_windows))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = make_v3_optimizer(model, lr=lr, weight_decay=0.01)
    warmup = min(300, max(1, max_steps // 6))
    n_train = len(data_train.inputs)
    gen = torch.Generator(device="cpu").manual_seed(seed * 10007 + 1337)

    history: list[dict] = []
    best_nll, best_step = float("inf"), 0
    best_state: dict[str, Tensor] | None = None
    train_loss_last, grad_norm_last = 0.0, 0.0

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
        grad_norm_last = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
        opt.step()
        train_loss_last = float(ce_mean.item())

        if (eval_every > 0 and step % eval_every == 0) or step == max_steps:
            ev = evaluate_v3(model, data_val, device, max_windows=val_windows, collect_details=False)
            history.append({"step": step, "val_nll": ev["nll"], "val_bpb": ev["bpb"], "val_ppl": ev["ppl"], "val_acc": ev["acc"]})
            if ev["nll"] < best_nll:
                best_nll = ev["nll"]
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg, "seed": seed, "best_step": best_step, "best_model": best_state}, ckpt_path)

    val = evaluate_v3(model, data_val, device, max_windows=val_windows, collect_details=True)
    val_replay = evaluate_mid_replay_v3(model, data_val, device, on_metrics=val, max_windows=val_windows)
    heldout = evaluate_v3(model, data_test, device, max_windows=0, collect_details=True) if data_test is not None else None
    lif_params: dict[str, dict] = {}
    with torch.no_grad():
        for sname, site in model.iter_lif_sites():
            b1, b2 = site.neuron.branch_retentions(dtype=torch.float32)
            entry: dict[str, object] = {
                "theta": [float(v) for v in site.theta.detach().cpu().tolist()],
                "a": [float(v) for v in site.neuron.a.detach().cpu().tolist()],
                "beta_1": [float(v) for v in b1.detach().cpu().tolist()],
                "beta_2": [float(v) for v in b2.detach().cpu().tolist()],
            }
            if site.neuron.d is not None:
                entry["d"] = [float(v) for v in site.neuron.d.detach().cpu().tolist()]
            if site.neuron.knee_m is not None:
                entry["knee_m"] = [float(v) for v in site.neuron.knee_m.detach().cpu().tolist()]
            lif_params[sname] = entry
    elapsed = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    return {
        "name": cfg["name"],
        "lif_site": cfg["lif_site"],
        "lif_variant": cfg["lif_variant"],
        "lif_reset": cfg["lif_reset"],
        "lif_surrogate": cfg["lif_surrogate"],
        "surr_alpha": cfg.get("surr_alpha", surr_alpha),
        "qk_modes": list(model.qk_modes),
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
        "val_mid_replay": val_replay,
        "lif_params": lif_params,
        "heldout_test": heldout,
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PolarLIF v3 single-factor ablation on Route 1 All-Spiking Causal Byte LM")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("PolarAttention/results/pa-polarlif-v3-smoke"))
    parser.add_argument(
        "--arm-set",
        choices=("v3_e_smoke", "v3_e_ablation_mag", "v3_e_ablation_full", "v3_e_l4_ssss"),
        default="v3_e_smoke",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps-T", type=int, default=1)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--val-windows", type=int, default=128)
    parser.add_argument("--calib-windows", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--rate-lambda", type=float, default=0.50)
    parser.add_argument("--surr-alpha", type=float, default=2.0)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    data: E1Data = prepare_corpus(args.data_dir, load_test=args.eval_test)
    arms = get_v3_arm_configs(args.arm_set)
    code_hashes = {
        "neuron_v3.py": hashlib.sha256((_REPO_ROOT / "PolarLIF" / "ptc_lif" / "neuron_v3.py").read_bytes()).hexdigest(),
        "polarlif_v3_lm.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    units_dir = args.output_dir / f"units_{args.arm_set}_T{args.steps_T}_L{args.n_layers}_s{args.max_steps}"
    units_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    t_all = time.perf_counter()
    for seed in args.seeds:
        for cfg in arms:
            unit_path = units_dir / f"seed{seed}_{_safe_arm_filename(cfg['name'])}.json"
            if unit_path.exists():
                rec = json.loads(unit_path.read_text(encoding="utf-8"))
                if (not args.eval_test) or (rec.get("heldout_test") is not None):
                    results.append(rec)
                    print(f"[seed {seed}] {cfg['name']:<20} [cached] val_nll={rec['val']['nll']:.4f}", flush=True)
                    continue

            rec = run_v3_arm(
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
                surr_alpha=args.surr_alpha,
                device=device,
                data_test=(data.heldout_test if args.eval_test else None),
                ckpt_path=(units_dir / f"seed{seed}_{_safe_arm_filename(cfg['name'])}.pt" if args.save_ckpt else None),
            )
            _atomic_write_json(unit_path, rec)
            results.append(rec)

            val = rec["val"]
            ls = val.get("lif_sites", {})
            parts = []
            for sname, ld in ls.items():
                exp_s = f"out={ld['carry_outer_frac']*100:4.1f}%" if cfg["lif_variant"] == "magnitude_pwl" else f"pos={ld['carry_pos_frac']*100:4.1f}%"
                parts.append(
                    f"{sname}:r={ld['rate']:.3f},th={ld['theta']:.2f},{exp_s},"
                    f"|db|={ld['beta_diff_mean']:.3f},z0={ld['surr_zero_frac']*100:4.1f}%,"
                    f"mg={ld['mid_band_grad_mean']:.3f},|H|max={ld['carry_abs_max']:.2f}"
                )
            rp = rec.get("val_mid_replay")
            if rp is not None:
                parts.append(f"mid_dNLL={rp['delta_nll_mid_minus_on']:+.4f}")
            extra = (" | " + " ; ".join(parts)) if parts else ""
            test_str = ""
            if rec["heldout_test"] is not None:
                ht = rec["heldout_test"]
                test_str = f" | TEST nll={ht['nll']:.4f} acc={ht['acc']*100:5.2f}%"
            print(
                f"[seed {seed}] {cfg['name']:<20} params={rec['params']:>7} "
                f"val_nll={val['nll']:.4f} ppl={val['ppl']:6.2f} acc={val['acc']*100:5.2f}%"
                f"{test_str}{extra} ({rec['elapsed_seconds']:.1f}s)",
                flush=True,
            )

    summary = {
        "version": VERSION,
        "arm_set": args.arm_set,
        "code_sha256": code_hashes,
        "seeds": args.seeds,
        "steps_T": args.steps_T,
        "n_layers": args.n_layers,
        "max_steps": args.max_steps,
        "surr_alpha": args.surr_alpha,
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
