"""PolarRWKV7LM: All-Spiking / Continuous Causal Byte Language Model built on PolarWKV7.

Architectural highlights combining PolarLM empirical findings with RWKV-7 (Goose):
  1. Optional frontend Site E ``PolarLIFV3(magnitude_pwl, reset='none')`` for multi-step
     lexeme integration (proven +0.14 nats on L=4 byte LM), or stateless Site E for clean
     ablation of RWKV-7's native recurrence.
  2. Residual-side causal 1-step token shift BEFORE spike quantization, ensuring that ALL
     large linear projections (``embed_out, proj_r/k/v/kap, out_proj, fc1, fc2, lm_head``)
     receive 100% strict sparse spikes in spiking modes (zero float multiplications in GEMMs).
  3. Spectral-stable Generalized Delta-Rule 2D matrix state ``S_t in R^{H x d_h x d_h}`` per
     layer (continuous, reset-free) with exact spike-count L2 normalization and negative
     eigenvalue support (``a_t in (0, 2)``).
  4. Stateless readout boundary Site D (no scalar LIF at ``lm_head``).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("PolarLIF", "PolarAttention", "PolarEncoder"):
    _p = str(_REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ptc_lif.neuron_v3 import PolarLIFV3, signed_event, surrogate_spike_grad  # noqa: E402
from polarattn.e1_lm import BATCH_SIZE, CALIB_WINDOWS, VOCAB_SIZE, ByteLMSplit  # noqa: E402

from .quantizer import (  # noqa: E402
    QUANT_MODES,
    RATE_TARGET,
    PolarSpikeQuantizer,
    _MIN_INIT_THETA,
    _MIN_THETA,
    _inverse_softplus,
    rate_loss,
    resolve_surrogate,
    stdnorm_last,
)
from .wkv7 import PolarWKV7, last_valid_token, token_shift_1step  # noqa: E402

_MIN_KNEE = 1e-3


def _analyze_valid_mask(
    valid_mask: Tensor,
    dtype: torch.dtype,
    *,
    all_valid_hint: bool | None = None,
) -> tuple[bool, bool, Tensor | None, Tensor | None]:
    """Compute ``(all_valid, has_reset, invalid_mask_3d, inv_valid_tokens)`` once per forward."""
    all_valid = bool(all_valid_hint) if all_valid_hint is not None else bool(valid_mask.all().item())
    if all_valid:
        return True, False, None, None
    has_reset = (valid_mask.shape[1] > 1) and bool((~valid_mask[:, :-1] & valid_mask[:, 1:]).any().item())
    invalid_mask = ~valid_mask[:, :, None]
    inv_valid_tokens = valid_mask.sum().clamp_min(1).to(dtype).reciprocal()
    return False, has_reset, invalid_mask, inv_valid_tokens


class PolarLIFV3EmbedSite(nn.Module):
    """Causal sequence-axis ``PolarLIFV3`` frontend site E operating on ``[B, L, C]``."""

    def __init__(
        self,
        channels: int,
        *,
        variant: str = "magnitude_pwl",
        reset: str = "none",
        surrogate: str = "atan",
        surr_alpha: float = 2.0,
        init_theta: float = 1.5,
    ) -> None:
        super().__init__()
        surrogate = resolve_surrogate(surrogate, "signed")
        self.channels = channels
        self.variant = variant
        self.reset = reset
        self.surrogate = surrogate
        self.surr_alpha = float(surr_alpha)
        self.rho = nn.Parameter(_inverse_softplus(torch.tensor(init_theta - _MIN_THETA, dtype=torch.float32)))
        self.neuron = PolarLIFV3(
            channels,
            variant=variant,
            reset=reset,
            surrogate=surrogate,
            surr_alpha=surr_alpha,
        )

    @property
    def theta(self) -> Tensor:
        return _MIN_THETA + F.softplus(self.rho)

    def forward(
        self,
        x: Tensor,
        valid_mask: Tensor,
        *,
        diagnostics: bool = False,
    ) -> tuple[Tensor, Tensor, dict | None]:
        u_norm = stdnorm_last(x, valid_mask)
        invalid = ~valid_mask[:, :, None]
        scaled = (u_norm / self.theta).masked_fill(invalid, 0.0)
        # Neuron expects time-major [L, B, C]
        out = self.neuron(scaled.transpose(0, 1).contiguous())
        spikes = out.spikes.transpose(0, 1).masked_fill(invalid, 0.0)
        pre_reset = out.pre_reset.transpose(0, 1)
        events = signed_event(pre_reset, surrogate=self.surrogate, alpha=self.surr_alpha).masked_fill(invalid, 0.0)

        stats = None
        if diagnostics:
            post_reset = out.post_reset.transpose(0, 1)
            stats = self._collect_diagnostics(spikes, pre_reset, post_reset, valid_mask)
        return spikes, events, stats

    @torch.no_grad()
    def _collect_diagnostics(
        self,
        spikes: Tensor,
        pre_reset: Tensor,
        post_reset: Tensor,
        valid_mask: Tensor,
    ) -> dict[str, float]:
        valid = valid_mask[:, :, None].expand_as(spikes)
        denom = float(valid.sum().item())
        ev = float(((spikes != 0) & valid).sum().item())
        neg = float(((spikes < 0) & valid).sum().item())
        g = surrogate_spike_grad(pre_reset, surrogate=self.surrogate, alpha=self.surr_alpha)
        z0 = float(((g == 0.0) & valid).sum().item())
        mid = (pre_reset.abs() < 0.5) & valid
        mid_cnt = float(mid.sum().item())
        mid_g = float(g[mid].double().sum().item()) if mid_cnt > 0 else 0.0

        if spikes.shape[1] >= 2:
            v_next = valid_mask[:, :-1] & valid_mask[:, 1:]
            carry = post_reset[:, :-1, :][v_next]
        else:
            carry = post_reset.new_empty((0, self.channels))
        c_cnt = float(carry.numel())
        c_abs = carry.abs()
        knee = self.neuron.knee_m.to(device=carry.device, dtype=carry.dtype) if self.neuron.knee_m is not None else 0.5
        b1, b2 = self.neuron.branch_retentions(dtype=torch.float32)
        return {
            "events": ev,
            "neg": neg,
            "denom": denom,
            "surr_zero_cnt": z0,
            "mid_band_cnt": mid_cnt,
            "mid_band_grad_sum": mid_g,
            "carry_cnt": c_cnt,
            "carry_pos_cnt": float((carry > 0).sum().item()) if c_cnt > 0 else 0.0,
            "carry_outer_cnt": float((c_abs > knee).sum().item()) if c_cnt > 0 else 0.0,
            "carry_abs_sum": float(c_abs.double().sum().item()) if c_cnt > 0 else 0.0,
            "carry_abs_max": float(c_abs.max().item()) if c_cnt > 0 else 0.0,
            "theta": float(self.theta.item()),
            "beta_1_mean": float(b1.mean().item()),
            "beta_2_mean": float(b2.mean().item()),
            "beta_diff_mean": float((b1 - b2).abs().mean().item()),
        }

    @torch.no_grad()
    def calibrate(self, raw_batches: list[tuple[Tensor, Tensor]], *, target_rate: float = RATE_TARGET) -> float:
        u_batches = [(stdnorm_last(x, m), m) for x, m in raw_batches]

        def eval_rate(theta_val: float) -> float:
            ev, den = 0.0, 0.0
            inv_th = 1.0 / theta_val
            for u, m in u_batches:
                scaled = (u * inv_th).masked_fill(~m[:, :, None], 0.0)
                s = self.neuron.forward_spikes(scaled.transpose(0, 1).contiguous()).transpose(0, 1)
                v = m[:, :, None].expand_as(s)
                ev += float(((s != 0) & v).sum().item())
                den += float(v.sum().item())
            return ev / max(den, 1.0)

        low, high = 0.25, 8.0
        while eval_rate(low) < target_rate and low > _MIN_INIT_THETA:
            low = max(_MIN_INIT_THETA, low * 0.5)
        while eval_rate(high) > target_rate and high < 64.0:
            high *= 2.0
        mid = 1.5
        for _ in range(28):
            mid = 0.5 * (low + high)
            if eval_rate(mid) > target_rate:
                low = mid
            else:
                high = mid
        self.rho.copy_(_inverse_softplus(torch.tensor(mid - _MIN_THETA, dtype=self.rho.dtype, device=self.rho.device)))

        # Calibrate per-channel median |H_carry| knee_m for magnitude_pwl
        if self.neuron.knee_m is not None:
            chunks = []
            for u, m in u_batches:
                scaled = (u / self.theta).masked_fill(~m[:, :, None], 0.0)
                out = self.neuron(scaled.transpose(0, 1).contiguous())
                post = out.post_reset.transpose(0, 1)
                if post.shape[1] >= 2:
                    v_next = m[:, :-1] & m[:, 1:]
                    chunks.append(post[:, :-1, :][v_next].abs().float().cpu())
            if chunks:
                med = torch.quantile(torch.cat(chunks, dim=0), 0.5, dim=0).clamp(min=_MIN_KNEE)
                self.neuron.knee_m.copy_(med.to(device=self.neuron.knee_m.device, dtype=self.neuron.knee_m.dtype))
        return float(self.theta.item())


class PolarRWKV7Block(nn.Module):
    """Single PolarRWKV-7 layer: 1-step residual token shift + PolarWKV7 Time-Mixing + Channel-Mixing."""

    def __init__(
        self,
        width: int,
        heads: int,
        ff_width: int,
        *,
        mode: str = "signed",
        rk_mode: str | None = None,
        r_mode: str | None = None,
        k_mode: str | None = None,
        v_mode: str | None = None,
        o_mode: str | None = None,
        in_mode: str | None = None,
        ffn_mode: str | None = None,
        f1_mode: str | None = None,
        f2_mode: str | None = None,
        surrogate: str = "atan",
        surr_alpha: float = 2.0,
        use_delta: bool = True,
        decouple_kappa: bool = False,
        use_token_shift: bool = True,
        a_max: float = 2.0,
        lora_rank: int = 16,
        rk_per_channel: bool = False,
        ch_balance_weight: float = 0.0,
        default_steps: int = 1,
        in_steps: int | None = None,
        rk_steps: int | None = None,
        vo_steps: int | None = None,
        f1_steps: int | None = None,
        f2_steps: int | None = None,
        use_v_first: bool = False,
        use_out_gate: bool = False,
        residual_init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.width = width
        self.mode = mode
        eff_rk = rk_mode if rk_mode is not None else mode
        eff_r = r_mode if r_mode is not None else eff_rk
        eff_k = k_mode if k_mode is not None else eff_rk
        eff_v = v_mode if v_mode is not None else mode
        eff_o = o_mode if o_mode is not None else eff_v
        eff_in = in_mode if in_mode is not None else eff_v
        eff_ffn = ffn_mode if ffn_mode is not None else mode
        eff_f1 = f1_mode if f1_mode is not None else eff_ffn
        eff_f2 = f2_mode if f2_mode is not None else eff_ffn
        eff_in_steps = int(in_steps) if in_steps is not None else int(default_steps)
        eff_rk_steps = int(rk_steps) if rk_steps is not None else int(default_steps)
        eff_vo_steps = int(vo_steps) if vo_steps is not None else int(default_steps)
        eff_f1_steps = int(f1_steps) if f1_steps is not None else int(default_steps)
        eff_f2_steps = int(f2_steps) if f2_steps is not None else int(default_steps)
        self.ffn_mode = eff_ffn
        self.f1_mode = eff_f1
        self.f2_mode = eff_f2
        self.use_token_shift = use_token_shift
        self.ch_balance_weight = float(ch_balance_weight)
        self.use_v_first = bool(use_v_first)
        self.use_out_gate = bool(use_out_gate)
        q_kw = dict(surrogate=surrogate, surr_alpha=surr_alpha)

        # Residual-side 1-step token shifts BEFORE spike quantization so every GEMM takes strict spikes
        if use_token_shift:
            self.tm_mix = nn.Parameter(torch.full((width,), 0.25))
            self.cm_mix = nn.Parameter(torch.full((width,), 0.25))
        else:
            self.register_parameter("tm_mix", None)
            self.register_parameter("cm_mix", None)

        self.in_quant = PolarSpikeQuantizer(eff_in, steps=eff_in_steps, param_shape=(), norm="std", **q_kw)
        self.wkv = PolarWKV7(
            width,
            heads=heads,
            mode=mode,
            rk_mode=eff_rk,
            r_mode=eff_r,
            k_mode=eff_k,
            v_mode=eff_v,
            o_mode=eff_o,
            surrogate=surrogate,
            surr_alpha=surr_alpha,
            use_delta=use_delta,
            decouple_kappa=decouple_kappa,
            use_token_shift=False,  # handled cleanly on residual stream pre-quantization
            a_max=a_max,
            lora_rank=lora_rank,
            rk_per_channel=rk_per_channel,
            ch_balance_weight=ch_balance_weight,
            steps=int(default_steps),
            rk_steps=eff_rk_steps,
            vo_steps=eff_vo_steps,
            use_v_first=self.use_v_first,
            use_out_gate=self.use_out_gate,
        )

        # Channel-Mixing (FFN)
        self.ffn_in_quant = PolarSpikeQuantizer(eff_f1, steps=eff_f1_steps, param_shape=(), norm="std", **q_kw)
        self.fc1 = nn.Linear(width, ff_width, bias=False)
        self.ffn_mid_quant = PolarSpikeQuantizer(eff_f2, steps=eff_f2_steps, param_shape=(), norm="std", **q_kw)
        self.fc2 = nn.Linear(ff_width, width, bias=False)
        nn.init.normal_(self.fc1.weight, mean=0.0, std=1.0 / math.sqrt(width))
        nn.init.normal_(self.fc2.weight, mean=0.0, std=float(residual_init_scale) / math.sqrt(ff_width))
        if float(residual_init_scale) != 1.0:
            with torch.no_grad():
                self.wkv.out_proj.weight.mul_(float(residual_init_scale))

    def _tm_input(
        self,
        x: Tensor,
        valid_mask: Tensor,
        prev_x: Tensor | None = None,
        *,
        all_valid: bool = False,
        invalid_mask: Tensor | None = None,
    ) -> Tensor:
        if self.tm_mix is None:
            return x
        return token_shift_1step(x, valid_mask, self.tm_mix, prev_x=prev_x, all_valid=all_valid, invalid_mask=invalid_mask)

    def _cm_input(
        self,
        x: Tensor,
        valid_mask: Tensor,
        prev_x: Tensor | None = None,
        *,
        all_valid: bool = False,
        invalid_mask: Tensor | None = None,
    ) -> Tensor:
        if self.cm_mix is None:
            return x
        return token_shift_1step(x, valid_mask, self.cm_mix, prev_x=prev_x, all_valid=all_valid, invalid_mask=invalid_mask)

    def forward_with_cache(
        self,
        x: Tensor,
        valid_mask: Tensor,
        *,
        diagnostics: bool = False,
        v_first: Tensor | None = None,
        state: dict | None = None,
        all_valid: bool | None = None,
        has_reset: bool | None = None,
        invalid_mask: Tensor | None = None,
        inv_valid_tokens: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict | None, dict, Tensor]:
        av = bool(all_valid) if all_valid is not None else False
        invalid = None if av else (invalid_mask if invalid_mask is not None else ~valid_mask[:, :, None])
        tm_prev = state.get("tm_prev") if state is not None else None
        cm_prev = state.get("cm_prev") if state is not None else None
        wkv_state = state.get("wkv") if state is not None else None

        # 1. Time-Mixing
        s_in, in_ev, st_in = self.in_quant(
            self._tm_input(x, valid_mask, prev_x=tm_prev, all_valid=av, invalid_mask=invalid),
            valid_mask,
            diagnostics=diagnostics,
            all_valid=av,
            invalid_mask=invalid,
        )
        mixed, wkv_rl, wkv_st, new_wkv_state, v_raw = self.wkv.forward_with_cache(
            s_in,
            valid_mask,
            diagnostics=diagnostics,
            v_first=v_first,
            state=wkv_state,
            all_valid=all_valid,
            has_reset=has_reset,
            invalid_mask=invalid,
            inv_valid_tokens=inv_valid_tokens,
        )
        x_mid = x + mixed
        if not av:
            assert invalid is not None
            x_mid = x_mid.masked_fill(invalid, 0.0)

        # 2. Channel-Mixing
        s_f1, f1_ev, st_f1 = self.ffn_in_quant(
            self._cm_input(x_mid, valid_mask, prev_x=cm_prev, all_valid=av, invalid_mask=invalid),
            valid_mask,
            diagnostics=diagnostics,
            all_valid=av,
            invalid_mask=invalid,
        )
        h_ff = self.fc1(s_f1)
        if not av:
            assert invalid is not None
            h_ff = h_ff.masked_fill(invalid, 0.0)
        if self.f2_mode == "continuous":
            # Standard RWKV-7 squared-ReLU FFN for continuous anchor
            h_act = F.relu(h_ff).square()
            f2_ev, st_f2 = None, None
        else:
            h_act, f2_ev, st_f2 = self.ffn_mid_quant(
                h_ff, valid_mask, diagnostics=diagnostics, all_valid=av, invalid_mask=invalid
            )
        ff_out = self.fc2(h_act)
        if not av:
            assert invalid is not None
            ff_out = ff_out.masked_fill(invalid, 0.0)
        x_out = x_mid + ff_out
        if not av:
            assert invalid is not None
            x_out = x_out.masked_fill(invalid, 0.0)

        rl = wkv_rl
        for quant, ev in ((self.in_quant, in_ev), (self.ffn_in_quant, f1_ev), (self.ffn_mid_quant, f2_ev)):
            if ev is not None:
                rl = rl + rate_loss(
                    ev,
                    valid_mask,
                    target=quant.rate_target,
                    ch_balance_weight=self.ch_balance_weight,
                    all_valid=av,
                    inv_valid_tokens=inv_valid_tokens,
                    events_already_masked=True,
                )

        stats = None
        if diagnostics:
            sites = dict(wkv_st["sites"]) if wkv_st is not None else {}
            if st_in is not None:
                sites["in"] = st_in
            if st_f1 is not None:
                sites["f1"] = st_f1
            if st_f2 is not None:
                sites["f2"] = st_f2
            stats = {"wkv": wkv_st["wkv"] if wkv_st is not None else None, "sites": sites}

        new_state = {
            "tm_prev": last_valid_token(x, valid_mask, all_valid=av) if self.tm_mix is not None else None,
            "cm_prev": last_valid_token(x_mid, valid_mask, all_valid=av) if self.cm_mix is not None else None,
            "wkv": new_wkv_state,
        }
        return x_out, rl, stats, new_state, v_raw

    def forward(
        self,
        x: Tensor,
        valid_mask: Tensor,
        *,
        diagnostics: bool = False,
        v_first: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict | None]:
        x_out, rl, stats, _, _ = self.forward_with_cache(
            x,
            valid_mask,
            diagnostics=diagnostics,
            v_first=v_first,
            state=None,
        )
        return x_out, rl, stats


class PolarRWKV7LM(nn.Module):
    """Causal byte-level Language Model built from PolarRWKV-7 blocks."""

    def __init__(
        self,
        *,
        mode: str = "signed",
        rk_mode: str | None = None,
        r_mode: str | None = None,
        k_mode: str | None = None,
        v_mode: str | None = None,
        o_mode: str | None = None,
        in_mode: str | None = None,
        e_mode: str | None = None,
        ffn_mode: str | None = None,
        f1_mode: str | None = None,
        f2_mode: str | None = None,
        deep_mode: str | None = None,
        embed_mode: str = "stateless",
        lif_variant: str = "magnitude_pwl",
        lif_reset: str = "none",
        surrogate: str = "atan",
        surr_alpha: float = 2.0,
        use_delta: bool = True,
        decouple_kappa: bool = False,
        use_token_shift: bool = True,
        a_max: float = 2.0,
        lora_rank: int = 16,
        rk_per_channel: bool = False,
        ch_balance_weight: float = 0.0,
        default_steps: int = 1,
        e_steps: int | None = None,
        in_steps: int | None = None,
        rk_steps: int | None = None,
        vo_steps: int | None = None,
        f1_steps: int | None = None,
        f2_steps: int | None = None,
        d_steps: int | None = None,
        use_v_first: bool = False,
        use_out_gate: bool = False,
        depth_scaled_init: bool = False,
        vocab_size: int = VOCAB_SIZE,
        n_layers: int = 4,
        width: int = 128,
        heads: int = 4,
        ff_width: int = 256,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if mode not in QUANT_MODES:
            raise ValueError(f"unknown mode: {mode!r}")
        if embed_mode not in ("continuous", "stateless", "lif_v3"):
            raise ValueError(f"unknown embed_mode: {embed_mode!r}")
        eff_rk = rk_mode if rk_mode is not None else mode
        eff_r = r_mode if r_mode is not None else eff_rk
        eff_k = k_mode if k_mode is not None else eff_rk
        eff_v = v_mode if v_mode is not None else mode
        eff_o = o_mode if o_mode is not None else eff_v
        eff_in = in_mode if in_mode is not None else eff_v
        eff_e = e_mode if e_mode is not None else eff_v
        eff_ffn = ffn_mode if ffn_mode is not None else mode
        eff_f1 = f1_mode if f1_mode is not None else eff_ffn
        eff_f2 = f2_mode if f2_mode is not None else eff_ffn
        eff_deep = deep_mode if deep_mode is not None else eff_v

        self.mode = mode
        self.rk_mode = eff_rk
        self.r_mode = eff_r
        self.k_mode = eff_k
        self.v_mode = eff_v
        self.o_mode = eff_o
        self.in_mode = eff_in
        self.e_mode = eff_e
        self.ffn_mode = eff_ffn
        self.f1_mode = eff_f1
        self.f2_mode = eff_f2
        self.deep_mode = eff_deep
        self.embed_mode = embed_mode
        self.use_delta = use_delta
        self.decouple_kappa = decouple_kappa
        self.rk_per_channel = bool(rk_per_channel)
        self.ch_balance_weight = float(ch_balance_weight)
        self.default_steps = int(default_steps)
        self.e_steps = int(e_steps) if e_steps is not None else int(default_steps)
        self.in_steps = int(in_steps) if in_steps is not None else int(default_steps)
        self.rk_steps = int(rk_steps) if rk_steps is not None else int(default_steps)
        self.vo_steps = int(vo_steps) if vo_steps is not None else int(default_steps)
        self.f1_steps = int(f1_steps) if f1_steps is not None else int(default_steps)
        self.f2_steps = int(f2_steps) if f2_steps is not None else int(default_steps)
        self.d_steps = int(d_steps) if d_steps is not None else int(default_steps)
        self.use_v_first = bool(use_v_first)
        self.use_out_gate = bool(use_out_gate)
        self.depth_scaled_init = bool(depth_scaled_init)
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.width = width
        self.heads = heads
        self.ff_width = ff_width

        torch.manual_seed(seed)
        self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=0)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.5)
        with torch.no_grad():
            self.token_embedding.weight[0].zero_()

        self.lif_e: PolarLIFV3EmbedSite | None = None
        self.embed_quant: PolarSpikeQuantizer | None = None
        if embed_mode == "lif_v3":
            self.lif_e = PolarLIFV3EmbedSite(
                width,
                variant=lif_variant,
                reset=lif_reset,
                surrogate=surrogate,
                surr_alpha=surr_alpha,
            )
            self.embed_out = nn.Linear(width, width, bias=False)
            nn.init.normal_(self.embed_out.weight, mean=0.0, std=1.0 / math.sqrt(width))
        elif embed_mode == "stateless":
            self.embed_quant = PolarSpikeQuantizer(
                eff_e, steps=self.e_steps, param_shape=(), norm="std", surrogate=surrogate, surr_alpha=surr_alpha
            )
            self.embed_out = nn.Linear(width, width, bias=False)
            nn.init.normal_(self.embed_out.weight, mean=0.0, std=1.0 / math.sqrt(width))
        else:
            self.embed_out = None

        self.blocks = nn.ModuleList(
            [
                PolarRWKV7Block(
                    width,
                    heads,
                    ff_width,
                    mode=mode,
                    rk_mode=eff_rk,
                    r_mode=eff_r,
                    k_mode=eff_k,
                    v_mode=eff_v,
                    o_mode=eff_o,
                    in_mode=eff_in,
                    ffn_mode=eff_ffn,
                    f1_mode=eff_f1,
                    f2_mode=eff_f2,
                    surrogate=surrogate,
                    surr_alpha=surr_alpha,
                    use_delta=use_delta,
                    decouple_kappa=decouple_kappa,
                    use_token_shift=use_token_shift,
                    a_max=a_max,
                    lora_rank=lora_rank,
                    rk_per_channel=rk_per_channel,
                    ch_balance_weight=ch_balance_weight,
                    default_steps=self.default_steps,
                    in_steps=self.in_steps,
                    rk_steps=self.rk_steps,
                    vo_steps=self.vo_steps,
                    f1_steps=self.f1_steps,
                    f2_steps=self.f2_steps,
                    use_v_first=(self.use_v_first and layer_idx > 0),
                    use_out_gate=self.use_out_gate,
                    residual_init_scale=(1.0 / math.sqrt(2.0 * n_layers) if self.depth_scaled_init else 1.0),
                )
                for layer_idx in range(n_layers)
            ]
        )

        # Readout boundary D (always stateless, matching our empirical depth law)
        self.deep_quant = PolarSpikeQuantizer(
            eff_deep, steps=self.d_steps, param_shape=(), norm="std", surrogate=surrogate, surr_alpha=surr_alpha
        )
        self.lm_head = nn.Linear(width, vocab_size, bias=True)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=1.0 / math.sqrt(width))
        nn.init.zeros_(self.lm_head.bias)

    def _embed_raw(self, ids: Tensor, valid_mask: Tensor, *, all_valid: bool = False, invalid_mask: Tensor | None = None) -> Tensor:
        emb = self.token_embedding(ids)
        if all_valid:
            return emb
        inv = invalid_mask if invalid_mask is not None else ~valid_mask[:, :, None]
        return emb.masked_fill(inv, 0.0)

    def forward(
        self,
        ids: Tensor,
        valid_mask: Tensor,
        *,
        details: bool = False,
        state: dict | None = None,
        return_state: bool = False,
        all_valid: bool | None = None,
    ) -> tuple:
        if self.lif_e is not None and (state is not None or return_state):
            raise NotImplementedError("Stateful chunked carry-over is not implemented for embed_mode='lif_v3'.")
        av, has_reset, invalid, inv_valid_tokens = _analyze_valid_mask(
            valid_mask, self.token_embedding.weight.dtype, all_valid_hint=all_valid
        )
        raw_emb = self._embed_raw(ids, valid_mask, all_valid=av, invalid_mask=invalid)
        rl = raw_emb.new_zeros(())
        st_e = None
        lif_e_diag = None

        if self.lif_e is not None:
            assert self.embed_out is not None
            s_e, e_ev, lif_e_diag = self.lif_e(raw_emb, valid_mask, diagnostics=details)
            rl = rl + rate_loss(
                e_ev,
                valid_mask,
                ch_balance_weight=self.ch_balance_weight,
                all_valid=av,
                inv_valid_tokens=inv_valid_tokens,
                events_already_masked=True,
            )
            x = self.embed_out(s_e)
            if not av:
                assert invalid is not None
                x = x.masked_fill(invalid, 0.0)
            st_e = lif_e_diag
        elif self.embed_quant is not None:
            assert self.embed_out is not None
            s_e, e_ev, st_e = self.embed_quant(raw_emb, valid_mask, diagnostics=details, all_valid=av, invalid_mask=invalid)
            if e_ev is not None:
                rl = rl + rate_loss(
                    e_ev,
                    valid_mask,
                    target=self.embed_quant.rate_target,
                    ch_balance_weight=self.ch_balance_weight,
                    all_valid=av,
                    inv_valid_tokens=inv_valid_tokens,
                    events_already_masked=True,
                )
            x = self.embed_out(s_e)
            if not av:
                assert invalid is not None
                x = x.masked_fill(invalid, 0.0)
        else:
            x = stdnorm_last(raw_emb, None if av else valid_mask)

        prev_block_states = state.get("blocks") if state is not None else None
        new_block_states: list[dict] = []
        block_stats: list[dict] = []
        v_first: Tensor | None = None
        for idx, blk in enumerate(self.blocks):
            blk_in_state = prev_block_states[idx] if prev_block_states is not None else None
            x, brl, bst, blk_out_state, v_raw = blk.forward_with_cache(
                x,
                valid_mask,
                diagnostics=details,
                v_first=(None if idx == 0 else v_first),
                state=blk_in_state,
                all_valid=av,
                has_reset=has_reset,
                invalid_mask=invalid,
                inv_valid_tokens=inv_valid_tokens,
            )
            if idx == 0:
                v_first = v_raw
            rl = rl + brl
            if return_state:
                new_block_states.append(blk_out_state)
            if details and bst is not None:
                block_stats.append(bst)

        deep, d_ev, st_d = self.deep_quant(x, valid_mask, diagnostics=details, all_valid=av, invalid_mask=invalid)
        if d_ev is not None:
            rl = rl + rate_loss(
                d_ev,
                valid_mask,
                target=self.deep_quant.rate_target,
                ch_balance_weight=self.ch_balance_weight,
                all_valid=av,
                inv_valid_tokens=inv_valid_tokens,
                events_already_masked=True,
            )
        logits = self.lm_head(deep)

        out_state = {"blocks": new_block_states} if return_state else None
        if details:
            info = {
                "embed": st_e,
                "lif_e": lif_e_diag,
                "blocks": block_stats,
                "deep": st_d,
            }
            return (logits, rl, info, out_state) if return_state else (logits, rl, info)
        return (logits, rl, out_state) if return_state else (logits, rl)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        greedy: bool = False,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Exact O(1)-state autoregressive decoding from ``prompt_ids`` of shape ``[B, L0]``."""
        self.eval()
        B, L0 = prompt_ids.shape
        if L0 == 0 or max_new_tokens <= 0:
            return prompt_ids.clone()
        device = prompt_ids.device
        vm_prompt = torch.ones((B, L0), dtype=torch.bool, device=device)
        logits, _, state = self.forward(prompt_ids, vm_prompt, return_state=True, all_valid=True)
        next_logits = logits[:, -1, :]
        generated: list[Tensor] = [prompt_ids]
        vm_one = torch.ones((B, 1), dtype=torch.bool, device=device)

        for step in range(max_new_tokens):
            if greedy or temperature <= 0.0:
                next_tok = next_logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = next_logits / float(temperature)
                if top_k is not None and 0 < top_k < scaled.shape[-1]:
                    vals, _ = torch.topk(scaled, top_k, dim=-1)
                    scaled = scaled.masked_fill(scaled < vals[:, -1:], float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1, generator=generator)
            generated.append(next_tok)
            if step + 1 < max_new_tokens:
                step_logits, _, state = self.forward(next_tok, vm_one, state=state, return_state=True, all_valid=True)
                next_logits = step_logits[:, -1, :]
        return torch.cat(generated, dim=1)

    @torch.no_grad()
    def calibrate(self, split: ByteLMSplit, *, max_windows: int = CALIB_WINDOWS, batch_size: int = BATCH_SIZE) -> None:
        """Single-pass O(L) calibration to each quantizer's own event target."""
        self.eval()
        device = self.token_embedding.weight.device
        n_cal = min(len(split.inputs), max_windows)

        batches: list[tuple[Tensor, Tensor]] = []
        for s in range(0, n_cal, batch_size):
            e = min(s + batch_size, n_cal)
            batches.append((split.inputs[s:e].to(device), split.valid_mask[s:e].to(device)))

        # 1. Embed site E
        raw_list = [(self._embed_raw(ids, vm), vm) for ids, vm in batches]
        if self.lif_e is not None:
            self.lif_e.calibrate(raw_list)
        elif self.embed_quant is not None and self.embed_quant.mode != "continuous":
            self.embed_quant.fit_values(raw_list)

        cur_x: list[tuple[Tensor, Tensor]] = []
        for raw, vm in raw_list:
            invalid = ~vm[:, :, None]
            if self.lif_e is not None:
                assert self.embed_out is not None
                x = self.embed_out(self.lif_e(raw, vm)[0]).masked_fill(invalid, 0.0)
            elif self.embed_quant is not None:
                assert self.embed_out is not None
                x = self.embed_out(self.embed_quant(raw, vm)[0]).masked_fill(invalid, 0.0)
            else:
                x = stdnorm_last(raw, vm)
            cur_x.append((x, vm))

        from .quantizer import rmsnorm_last
        from .wkv7 import wkv7_recurrence

        v_first_list: list[Tensor | None] = [None] * len(cur_x)

        # 2. Blocks sequentially (each layer runs once, O(n_layers) instead of O(n_layers^2))
        for idx, blk in enumerate(self.blocks):
            tm_list = [(blk._tm_input(x, vm), vm) for x, vm in cur_x]
            if blk.in_quant.mode != "continuous":
                blk.in_quant.fit_values(tm_list)

            pre_list: list[dict[str, Tensor]] = []
            for b_i, (tm_x, vm) in enumerate(tm_list):
                s_in = blk.in_quant(tm_x, vm)[0]
                pre = blk.wkv.project_pre(s_in, vm, v_first=(None if idx == 0 else v_first_list[b_i]))
                pre_list.append(pre)
            if idx == 0:
                v_first_list = [pre["v_raw"] for pre in pre_list]

            if (
                blk.wkv.r_quant.mode != "continuous"
                or blk.wkv.k_quant.mode != "continuous"
                or blk.wkv.v_quant.mode != "continuous"
            ):
                blk.wkv.r_quant.fit_values([(pre["r"], vm) for pre, (_, vm) in zip(pre_list, cur_x)])
                blk.wkv.k_quant.fit_values([(pre["k"], vm) for pre, (_, vm) in zip(pre_list, cur_x)])
                blk.wkv.v_quant.fit_values([(pre["v"], vm) for pre, (_, vm) in zip(pre_list, cur_x)])
                if blk.wkv.kap_quant is not None:
                    blk.wkv.kap_quant.fit_values([(pre["kap"], vm) for pre, (_, vm) in zip(pre_list, cur_x)])

            yn_list: list[tuple[Tensor, Tensor]] = []
            for pre, (_, vm) in zip(pre_list, cur_x):
                r = blk.wkv.r_quant(pre["r"], vm)[0]
                k = blk.wkv.k_quant(pre["k"], vm)[0]
                v = blk.wkv.v_quant(pre["v"], vm)[0]
                kap = blk.wkv.kap_quant(pre["kap"], vm)[0] if blk.wkv.kap_quant is not None else k
                yh, _ = wkv7_recurrence(
                    r, k, v, kap, pre["w"], pre["a"], blk.wkv.bonus, vm,
                    use_delta=blk.wkv.use_delta, is_spike=blk.wkv.is_spike, write_scale="iclr",
                )
                yn = rmsnorm_last(yh, vm).flatten(2) * blk.wkv.out_gain[None, None, :]
                if "g_out" in pre:
                    yn = yn * pre["g_out"]
                yn_list.append((yn, vm))

            if blk.wkv.o_quant.mode != "continuous":
                blk.wkv.o_quant.fit_values(yn_list)

            x_mid_list: list[tuple[Tensor, Tensor]] = []
            cm_list: list[tuple[Tensor, Tensor]] = []
            for (x, vm), (yn, _) in zip(cur_x, yn_list):
                invalid = ~vm[:, :, None]
                s_out = blk.wkv.o_quant(yn, vm)[0]
                mixed = blk.wkv.out_proj(s_out).masked_fill(invalid, 0.0)
                x_mid = (x + mixed).masked_fill(invalid, 0.0)
                x_mid_list.append((x_mid, vm))
                cm_list.append((blk._cm_input(x_mid, vm), vm))

            if blk.ffn_in_quant.mode != "continuous":
                blk.ffn_in_quant.fit_values(cm_list)

            h_ff_list: list[tuple[Tensor, Tensor]] = []
            for cm_x, vm in cm_list:
                s_f1 = blk.ffn_in_quant(cm_x, vm)[0]
                h_ff = blk.fc1(s_f1).masked_fill(~vm[:, :, None], 0.0)
                h_ff_list.append((h_ff, vm))

            if blk.ffn_mid_quant.mode != "continuous":
                blk.ffn_mid_quant.fit_values(h_ff_list)

            next_x: list[tuple[Tensor, Tensor]] = []
            for (x_mid, vm), (h_ff, _) in zip(x_mid_list, h_ff_list):
                invalid = ~vm[:, :, None]
                if blk.f2_mode == "continuous":
                    h_act = F.relu(h_ff).square()
                else:
                    h_act = blk.ffn_mid_quant(h_ff, vm)[0]
                ff_out = blk.fc2(h_act).masked_fill(invalid, 0.0)
                next_x.append(((x_mid + ff_out).masked_fill(invalid, 0.0), vm))
            cur_x = next_x

        # 3. Readout site D
        if self.deep_quant.mode != "continuous":
            self.deep_quant.fit_values(cur_x)


class PolarRWKV7Classifier(nn.Module):
    """All-Spiking / Continuous Causal Sequence-Pair or Document Classifier built on PolarRWKV-7.

    Designed for head-to-head comparison against ``PolarAttention`` on MultiNLI 1.0
    (``[premise] <SEP> [hypothesis]``) as well as single-document classification:
      - Adds learned segment embeddings BEFORE ``embed_quant`` so ``embed_out`` still
        receives 100% strict sparse spikes.
      - Stacks ``n_layers`` ``PolarRWKV7Block`` modules with optional depth-scaled
        residual exit init (``1 / sqrt(2 * n_layers)``) and RWKV-7 Goose ``v_first`` / ``g_out``.
      - Readout head consumes ONLY ``deep_quant(x)`` hard integer spikes via strictly
        linear pooling ``[mean(deep_prem), mean(deep_hyp), last_valid(deep)] -> Linear(3d, C)``
        (or ``[mean(deep), last_valid(deep)] -> Linear(2d, C)`` for single-segment tasks).
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        num_classes: int = 3,
        num_segments: int = 2,
        n_layers: int = 2,
        width: int = 128,
        heads: int = 4,
        ff_width: int = 256,
        mode: str = "signed",
        rk_mode: str | None = None,
        r_mode: str | None = None,
        k_mode: str | None = None,
        v_mode: str | None = None,
        o_mode: str | None = None,
        in_mode: str | None = None,
        e_mode: str | None = None,
        ffn_mode: str | None = None,
        f1_mode: str | None = None,
        f2_mode: str | None = None,
        deep_mode: str | None = None,
        embed_mode: str = "stateless",
        surrogate: str = "mode_matched",
        surr_alpha: float = 2.0,
        use_delta: bool = True,
        use_token_shift: bool = True,
        a_max: float = 2.0,
        lora_rank: int = 16,
        ch_balance_weight: float = 0.0,
        default_steps: int = 4,
        use_v_first: bool = False,
        use_out_gate: bool = False,
        depth_scaled_init: bool = True,
        pair_mode: bool = True,
        dropout: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if mode not in QUANT_MODES:
            raise ValueError(f"unknown mode: {mode!r}")
        if embed_mode not in ("continuous", "stateless"):
            raise ValueError(f"unknown embed_mode: {embed_mode!r}")

        eff_rk = rk_mode if rk_mode is not None else mode
        eff_r = r_mode if r_mode is not None else eff_rk
        eff_k = k_mode if k_mode is not None else eff_rk
        eff_v = v_mode if v_mode is not None else mode
        eff_o = o_mode if o_mode is not None else eff_v
        eff_in = in_mode if in_mode is not None else eff_v
        eff_e = e_mode if e_mode is not None else eff_v
        eff_ffn = ffn_mode if ffn_mode is not None else mode
        eff_f1 = f1_mode if f1_mode is not None else eff_ffn
        eff_f2 = f2_mode if f2_mode is not None else eff_ffn
        eff_deep = deep_mode if deep_mode is not None else eff_v

        self.vocab_size = int(vocab_size)
        self.num_classes = int(num_classes)
        self.num_segments = int(num_segments)
        self.n_layers = int(n_layers)
        self.width = int(width)
        self.heads = int(heads)
        self.ff_width = int(ff_width)
        self.mode = mode
        self.default_steps = int(default_steps)
        self.use_v_first = bool(use_v_first)
        self.use_out_gate = bool(use_out_gate)
        self.depth_scaled_init = bool(depth_scaled_init)
        self.ch_balance_weight = float(ch_balance_weight)
        self.pair_mode = bool(pair_mode)
        self.dropout_p = float(dropout)
        self.emb_drop = nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()
        self.head_drop = nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()

        torch.manual_seed(seed)
        self.token_embedding = nn.Embedding(self.vocab_size, self.width, padding_idx=0)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.5)
        with torch.no_grad():
            self.token_embedding.weight[0].zero_()

        if self.num_segments > 1:
            self.seg_embedding: nn.Embedding | None = nn.Embedding(self.num_segments, self.width)
            nn.init.normal_(self.seg_embedding.weight, mean=0.0, std=0.1)
        else:
            self.seg_embedding = None

        if embed_mode == "stateless":
            self.embed_quant: PolarSpikeQuantizer | None = PolarSpikeQuantizer(
                eff_e, steps=self.default_steps, param_shape=(), norm="std", surrogate=surrogate, surr_alpha=surr_alpha
            )
            self.embed_out: nn.Linear | None = nn.Linear(self.width, self.width, bias=False)
            nn.init.normal_(self.embed_out.weight, mean=0.0, std=1.0 / math.sqrt(self.width))
        else:
            self.embed_quant = None
            self.embed_out = None

        res_scale = (1.0 / math.sqrt(2.0 * self.n_layers)) if self.depth_scaled_init else 1.0
        self.blocks = nn.ModuleList(
            [
                PolarRWKV7Block(
                    self.width,
                    self.heads,
                    self.ff_width,
                    mode=mode,
                    rk_mode=eff_rk,
                    r_mode=eff_r,
                    k_mode=eff_k,
                    v_mode=eff_v,
                    o_mode=eff_o,
                    in_mode=eff_in,
                    ffn_mode=eff_ffn,
                    f1_mode=eff_f1,
                    f2_mode=eff_f2,
                    surrogate=surrogate,
                    surr_alpha=surr_alpha,
                    use_delta=use_delta,
                    use_token_shift=use_token_shift,
                    a_max=a_max,
                    lora_rank=lora_rank,
                    ch_balance_weight=ch_balance_weight,
                    default_steps=self.default_steps,
                    use_v_first=(self.use_v_first and layer_idx > 0),
                    use_out_gate=self.use_out_gate,
                    residual_init_scale=res_scale,
                )
                for layer_idx in range(self.n_layers)
            ]
        )

        self.deep_quant = PolarSpikeQuantizer(
            eff_deep, steps=self.default_steps, param_shape=(), norm="std", surrogate=surrogate, surr_alpha=surr_alpha
        )
        head_in = (3 * self.width) if self.pair_mode else (2 * self.width)
        self.cls_head = nn.Linear(head_in, self.num_classes, bias=True)
        nn.init.normal_(self.cls_head.weight, mean=0.0, std=1.0 / math.sqrt(head_in))
        nn.init.zeros_(self.cls_head.bias)

    def _embed_raw(
        self,
        tokens: Tensor,
        valid_mask: Tensor,
        seg_ids: Tensor | None = None,
        *,
        all_valid: bool = False,
        invalid_mask: Tensor | None = None,
    ) -> Tensor:
        emb = self.token_embedding(tokens)
        if self.seg_embedding is not None and seg_ids is not None:
            emb = emb + self.seg_embedding(seg_ids)
        if all_valid:
            return emb
        inv = invalid_mask if invalid_mask is not None else ~valid_mask[:, :, None]
        return emb.masked_fill(inv, 0.0)

    def _pool_deep(
        self,
        deep: Tensor,
        valid_mask: Tensor,
        prem_mask: Tensor | None,
        hyp_mask: Tensor | None,
    ) -> Tensor:
        B = deep.shape[0]
        lengths = valid_mask.long().sum(dim=1)
        last_idx = (lengths - 1).clamp_min(0)
        last_tok = deep[torch.arange(B, device=deep.device), last_idx]
        last_tok = last_tok * (lengths > 0).to(deep.dtype).unsqueeze(-1)

        if self.pair_mode:
            assert prem_mask is not None and hyp_mask is not None
            pm = prem_mask.to(deep.dtype).unsqueeze(-1)
            hm = hyp_mask.to(deep.dtype).unsqueeze(-1)
            prem_mean = (deep * pm).sum(dim=1) / pm.sum(dim=1).clamp_min(1.0)
            hyp_mean = (deep * hm).sum(dim=1) / hm.sum(dim=1).clamp_min(1.0)
            return torch.cat([prem_mean, hyp_mean, last_tok], dim=-1)

        vm = valid_mask.to(deep.dtype).unsqueeze(-1)
        all_mean = (deep * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
        return torch.cat([all_mean, last_tok], dim=-1)

    def forward(
        self,
        tokens: Tensor,
        valid_mask: Tensor,
        *,
        seg_ids: Tensor | None = None,
        prem_mask: Tensor | None = None,
        hyp_mask: Tensor | None = None,
        details: bool = False,
        all_valid: bool | None = None,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, dict]:
        av, has_reset, invalid, inv_valid_tokens = _analyze_valid_mask(
            valid_mask, self.token_embedding.weight.dtype, all_valid_hint=all_valid
        )
        raw_emb = self.emb_drop(self._embed_raw(tokens, valid_mask, seg_ids, all_valid=av, invalid_mask=invalid))
        if not av:
            assert invalid is not None
            raw_emb = raw_emb.masked_fill(invalid, 0.0)
        rl = raw_emb.new_zeros(())
        st_e = None

        if self.embed_quant is not None:
            assert self.embed_out is not None
            s_e, e_ev, st_e = self.embed_quant(raw_emb, valid_mask, diagnostics=details, all_valid=av, invalid_mask=invalid)
            if e_ev is not None:
                rl = rl + rate_loss(
                    e_ev,
                    valid_mask,
                    target=self.embed_quant.rate_target,
                    ch_balance_weight=self.ch_balance_weight,
                    all_valid=av,
                    inv_valid_tokens=inv_valid_tokens,
                    events_already_masked=True,
                )
            x = self.embed_out(s_e)
            if not av:
                assert invalid is not None
                x = x.masked_fill(invalid, 0.0)
        else:
            x = stdnorm_last(raw_emb, None if av else valid_mask)

        block_stats: list[dict] = []
        v_first: Tensor | None = None
        for idx, blk in enumerate(self.blocks):
            x, brl, bst, _, v_raw = blk.forward_with_cache(
                x,
                valid_mask,
                diagnostics=details,
                v_first=(None if idx == 0 else v_first),
                all_valid=av,
                has_reset=has_reset,
                invalid_mask=invalid,
                inv_valid_tokens=inv_valid_tokens,
            )
            if idx == 0:
                v_first = v_raw
            rl = rl + brl
            if details and bst is not None:
                block_stats.append(bst)

        deep, d_ev, st_d = self.deep_quant(x, valid_mask, diagnostics=details, all_valid=av, invalid_mask=invalid)
        if d_ev is not None:
            rl = rl + rate_loss(
                d_ev,
                valid_mask,
                target=self.deep_quant.rate_target,
                ch_balance_weight=self.ch_balance_weight,
                all_valid=av,
                inv_valid_tokens=inv_valid_tokens,
                events_already_masked=True,
            )

        feat = self.head_drop(self._pool_deep(deep, valid_mask, prem_mask, hyp_mask))
        logits = self.cls_head(feat)

        if details:
            return logits, rl, {"embed": st_e, "blocks": block_stats, "deep": st_d}
        return logits, rl

    @torch.no_grad()
    def calibrate_rows(
        self,
        tokens: Tensor,
        valid_mask: Tensor,
        *,
        seg_ids: Tensor | None = None,
        max_rows: int = 2048,
        batch_size: int = 128,
    ) -> None:
        """Single-pass O(L) layer-by-layer calibration so every spiking site starts at 0.200."""
        self.eval()
        device = self.token_embedding.weight.device
        n_cal = min(len(tokens), max_rows)

        raw_list: list[tuple[Tensor, Tensor]] = []
        for s in range(0, n_cal, batch_size):
            e = min(s + batch_size, n_cal)
            t = tokens[s:e].to(device)
            vm = valid_mask[s:e].to(device)
            sg = seg_ids[s:e].to(device) if seg_ids is not None else None
            raw_list.append((self._embed_raw(t, vm, sg), vm))

        if self.embed_quant is not None and self.embed_quant.mode != "continuous":
            self.embed_quant.fit_values(raw_list)

        cur_x: list[tuple[Tensor, Tensor]] = []
        for raw, vm in raw_list:
            if self.embed_quant is not None:
                assert self.embed_out is not None
                x = self.embed_out(self.embed_quant(raw, vm)[0]).masked_fill(~vm[:, :, None], 0.0)
            else:
                x = stdnorm_last(raw, vm)
            cur_x.append((x, vm))

        from .quantizer import rmsnorm_last
        from .wkv7 import wkv7_recurrence

        v_first_list: list[Tensor | None] = [None] * len(cur_x)

        for idx, blk in enumerate(self.blocks):
            tm_list = [(blk._tm_input(x, vm), vm) for x, vm in cur_x]
            if blk.in_quant.mode != "continuous":
                blk.in_quant.fit_values(tm_list)

            pre_list: list[dict[str, Tensor]] = []
            for b_i, (tm_x, vm) in enumerate(tm_list):
                s_in = blk.in_quant(tm_x, vm)[0]
                pre = blk.wkv.project_pre(s_in, vm, v_first=(None if idx == 0 else v_first_list[b_i]))
                pre_list.append(pre)
            if idx == 0:
                v_first_list = [pre["v_raw"] for pre in pre_list]

            if (
                blk.wkv.r_quant.mode != "continuous"
                or blk.wkv.k_quant.mode != "continuous"
                or blk.wkv.v_quant.mode != "continuous"
            ):
                blk.wkv.r_quant.fit_values([(pre["r"], vm) for pre, (_, vm) in zip(pre_list, cur_x)])
                blk.wkv.k_quant.fit_values([(pre["k"], vm) for pre, (_, vm) in zip(pre_list, cur_x)])
                blk.wkv.v_quant.fit_values([(pre["v"], vm) for pre, (_, vm) in zip(pre_list, cur_x)])

            yn_list: list[tuple[Tensor, Tensor]] = []
            for pre, (_, vm) in zip(pre_list, cur_x):
                r = blk.wkv.r_quant(pre["r"], vm)[0]
                k = blk.wkv.k_quant(pre["k"], vm)[0]
                v = blk.wkv.v_quant(pre["v"], vm)[0]
                yh, _ = wkv7_recurrence(
                    r, k, v, k, pre["w"], pre["a"], blk.wkv.bonus, vm,
                    use_delta=blk.wkv.use_delta, is_spike=blk.wkv.is_spike, write_scale="iclr",
                )
                yn = rmsnorm_last(yh, vm).flatten(2) * blk.wkv.out_gain[None, None, :]
                if "g_out" in pre:
                    yn = yn * pre["g_out"]
                yn_list.append((yn, vm))

            if blk.wkv.o_quant.mode != "continuous":
                blk.wkv.o_quant.fit_values(yn_list)

            x_mid_list: list[tuple[Tensor, Tensor]] = []
            cm_list: list[tuple[Tensor, Tensor]] = []
            for (x, vm), (yn, _) in zip(cur_x, yn_list):
                invalid = ~vm[:, :, None]
                s_out = blk.wkv.o_quant(yn, vm)[0]
                mixed = blk.wkv.out_proj(s_out).masked_fill(invalid, 0.0)
                x_mid = (x + mixed).masked_fill(invalid, 0.0)
                x_mid_list.append((x_mid, vm))
                cm_list.append((blk._cm_input(x_mid, vm), vm))

            if blk.ffn_in_quant.mode != "continuous":
                blk.ffn_in_quant.fit_values(cm_list)

            h_ff_list: list[tuple[Tensor, Tensor]] = []
            for cm_x, vm in cm_list:
                s_f1 = blk.ffn_in_quant(cm_x, vm)[0]
                h_ff = blk.fc1(s_f1).masked_fill(~vm[:, :, None], 0.0)
                h_ff_list.append((h_ff, vm))

            if blk.ffn_mid_quant.mode != "continuous":
                blk.ffn_mid_quant.fit_values(h_ff_list)

            next_x: list[tuple[Tensor, Tensor]] = []
            for (x_mid, vm), (h_ff, _) in zip(x_mid_list, h_ff_list):
                invalid = ~vm[:, :, None]
                if blk.f2_mode == "continuous":
                    h_act = F.relu(h_ff).square()
                else:
                    h_act = blk.ffn_mid_quant(h_ff, vm)[0]
                ff_out = blk.fc2(h_act).masked_fill(invalid, 0.0)
                next_x.append(((x_mid + ff_out).masked_fill(invalid, 0.0), vm))
            cur_x = next_x

        if self.deep_quant.mode != "continuous":
            self.deep_quant.fit_values(cur_x)
