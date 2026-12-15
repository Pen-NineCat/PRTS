"""Spectral-stable Generalized Delta-Rule WKV-7 Time-Mixing for PolarRWKV.

Implements the RWKV-7 (Goose) online L2-gradient-descent fast-weight recurrence in a form
that works identically for continuous floating-point vectors and sparse ternary/binary spikes:

    S_dec = S_{t-1} diag(w_t)                                      # w_t in (0, 1)^{d_h}
    S_t   = S_dec - a_t (S_dec kappa_hat_t) kappa_hat_t^T          # Householder erasure, a_t in (0, 2)
                  + eta_t v_t k_hat_t^T                            # associative write
    y_t   = S_t r_hat_t + ((bonus * r_hat_t)^T k_hat_t) v_t        # readout + direct bonus

Includes an exact chunkwise parallel WY formulation (``chunk_size=16``) for tied-key
WKV-7 (``kappa is k``) and additive fast weights, achieving ~5.5x speedup on CUDA with
< 1e-6 forward and ~1e-5 backward equivalence to the sequential step-by-step recurrence.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .quantizer import PolarSpikeQuantizer, rate_loss, rmsnorm_last

_WY_BASIS_CACHE: dict[tuple[torch.device, torch.dtype, int], tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = {}


def _get_wy_basis(device: torch.device, dtype: torch.dtype, c: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    key = (device, dtype, c)
    cached = _WY_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    tril_bool = torch.tril(torch.ones((c, c), dtype=torch.bool, device=device))
    strict_bool = torch.tril(torch.ones((c, c), dtype=torch.bool, device=device), diagonal=-1)
    tril_f = tril_bool.to(dtype)[None, :, :]
    strict_f = strict_bool.to(dtype)[None, :, :]
    eye_f = torch.eye(c, dtype=dtype, device=device)[None, :, :]
    basis = (tril_bool, strict_bool, tril_f, strict_f, eye_f)
    _WY_BASIS_CACHE[key] = basis
    return basis


def unit_norm_vec(x: Tensor, *, is_spike: bool, eps: float = 1e-4) -> Tensor:
    """Unit-L2 normalize along last dim with zero-vector safety and bounded Jacobian."""
    sq = x.square().sum(dim=-1, keepdim=True)
    min_sq = 1.0 if is_spike else eps
    return x * torch.rsqrt(sq.clamp_min(min_sq))


def _wkv7_step_single(
    r_hat: Tensor,      # [B, 1, H, dh]
    k_hat: Tensor,      # [B, 1, H, dh]
    v: Tensor,          # [B, 1, H, dh]
    kap_hat: Tensor,    # [B, 1, H, dh]
    w: Tensor,          # [B, 1, H, dh]
    a: Tensor,          # [B, 1, H]
    bonus: Tensor,      # [H, dh]
    valid_mask: Tensor, # [B, 1] bool
    *,
    use_delta: bool,
    tied_kappa: bool,
    write_scale: str,
    init_state: Tensor | None,
    all_valid: bool,
) -> tuple[Tensor, Tensor]:
    """Zero-sync fast path for single-token (L == 1) autoregressive decoding."""
    B, _, H, dh = r_hat.shape
    BH = B * H
    r0 = r_hat[:, 0].reshape(BH, dh)
    k0 = k_hat[:, 0].reshape(BH, dh)
    v0 = v[:, 0].reshape(BH, dh)
    kap0 = k0 if tied_kappa else kap_hat[:, 0].reshape(BH, dh)
    w0 = w[:, 0].reshape(BH, dh)
    a0 = a[:, 0].reshape(BH, 1)
    bonus_bh = bonus[None, :, :].expand(B, H, dh).reshape(BH, dh)

    if init_state is None:
        state = r_hat.new_zeros((BH, dh, dh))
        s_dec = state
    else:
        state = init_state.to(device=r_hat.device, dtype=r_hat.dtype).reshape(BH, dh, dh)
        s_dec = state * w0.unsqueeze(1)

    if use_delta:
        if tied_kappa and write_scale == "iclr":
            if init_state is None:
                u0 = a0 * v0
            else:
                old_v = torch.bmm(s_dec, k0.unsqueeze(2)).squeeze(2)
                u0 = a0 * (v0 - old_v)
            s_cand = torch.baddbmm(s_dec, u0.unsqueeze(2), k0.unsqueeze(1))
        else:
            write_lhs = (a0 * v0 if write_scale == "iclr" else v0).unsqueeze(2)
            if init_state is None:
                s_cand = torch.bmm(write_lhs, k0.unsqueeze(1))
            else:
                old_v = torch.bmm(s_dec, kap0.unsqueeze(2)).squeeze(2)
                s_cand = torch.baddbmm(
                    torch.baddbmm(s_dec, (a0 * old_v).unsqueeze(2), kap0.unsqueeze(1), alpha=-1.0),
                    write_lhs,
                    k0.unsqueeze(1),
                )
    else:
        s_cand = torch.baddbmm(s_dec, v0.unsqueeze(2), k0.unsqueeze(1))

    if all_valid:
        state = s_cand
        y_mem = torch.bmm(state, r0.unsqueeze(2)).squeeze(2)
        b_coeff = ((bonus_bh * r0) * k0).sum(dim=-1, keepdim=True)
        y0 = y_mem + b_coeff * v0
    else:
        vm0 = valid_mask[:, 0].to(dtype=r_hat.dtype)[:, None].expand(B, H).reshape(BH, 1)
        state = s_cand * vm0.unsqueeze(2)
        y_mem = torch.bmm(state, r0.unsqueeze(2)).squeeze(2)
        b_coeff = ((bonus_bh * r0) * k0).sum(dim=-1, keepdim=True)
        y0 = (y_mem + b_coeff * v0) * vm0

    return y0.reshape(B, 1, H, dh), state.reshape(B, H, dh, dh)


def _wkv7_chunkwise_tied(
    r_hat: Tensor,      # [B, L, H, dh]
    k_hat: Tensor,      # [B, L, H, dh]
    v: Tensor,          # [B, L, H, dh]
    w: Tensor,          # [B, L, H, dh]
    a: Tensor,          # [B, L, H]
    bonus: Tensor,      # [H, dh]
    valid_mask: Tensor, # [B, L] bool
    *,
    use_delta: bool,
    chunk_size: int = 16,
    init_state: Tensor | None = None,  # [B, H, dh, dh]
    all_valid: bool | None = None,
    has_reset: bool | None = None,
    assume_3d_safe: bool = False,
) -> tuple[Tensor, Tensor]:
    """Exact Batched Chunkwise-WY recurrence for tied-key WKV-7 (``kappa == k``, ``write_scale='iclr'``)."""
    B, L, H, dh = r_hat.shape
    BH = B * H
    if L == 0:
        state = (
            r_hat.new_zeros((B, H, dh, dh))
            if init_state is None
            else init_state.to(device=r_hat.device, dtype=r_hat.dtype).reshape(B, H, dh, dh)
        )
        return r_hat.new_empty((B, 0, H, dh)), state

    has_invalid = (not all_valid) if all_valid is not None else (not bool(valid_mask.all().item()))
    if has_reset is None:
        has_reset = has_invalid and (L > 1) and bool((~valid_mask[:, :-1] & valid_mask[:, 1:]).any().item())

    bonus_bh = bonus[None, :, :].expand(B, H, dh).reshape(BH, 1, dh)

    if has_invalid:
        vm_f = valid_mask.to(dtype=r_hat.dtype)
        vm_4 = vm_f[:, :, None, None]
        r_bh = (r_hat * vm_4).permute(0, 2, 1, 3).reshape(BH, L, dh)
        k_bh = (k_hat * vm_4).permute(0, 2, 1, 3).reshape(BH, L, dh)
        v_bh = (v * vm_4).permute(0, 2, 1, 3).reshape(BH, L, dh)
        # Keep w = 1.0 on masked positions so log(w) = 0 (no artificial 4D fallback or clamping distortion).
        w_bh = torch.where(valid_mask[:, :, None, None], w, 1.0).permute(0, 2, 1, 3).reshape(BH, L, dh)
        a_bh = (a * vm_f[:, :, None]).permute(0, 2, 1).reshape(BH, L)
        vm_bh = vm_f[:, None, :].expand(B, H, L).reshape(BH, L)
    else:
        r_bh = r_hat.permute(0, 2, 1, 3).reshape(BH, L, dh)
        k_bh = k_hat.permute(0, 2, 1, 3).reshape(BH, L, dh)
        v_bh = v.permute(0, 2, 1, 3).reshape(BH, L, dh)
        w_bh = w.permute(0, 2, 1, 3).reshape(BH, L, dh)
        a_bh = a.permute(0, 2, 1).reshape(BH, L)
        vm_bh = None

    y_bonus = ((bonus_bh * r_bh) * k_bh).sum(dim=-1, keepdim=True) * v_bh

    if has_reset:
        # Rare mid-sequence False -> True reset path: handle chunks with internal resets step-by-step.
        assert vm_bh is not None
        if init_state is None:
            state = r_hat.new_zeros((BH, dh, dh))
        else:
            state = init_state.to(device=r_hat.device, dtype=r_hat.dtype).reshape(BH, dh, dh)
        c_full = min(chunk_size, L)
        tril_full, strict_full, tril_f_full, strict_f_full, eye_full = _get_wy_basis(r_hat.device, r_hat.dtype, c_full)
        y_chunks: list[Tensor] = []
        for start in range(0, L, chunk_size):
            end = min(start + chunk_size, L)
            C = end - start
            rc = r_bh[:, start:end, :]
            kc = k_bh[:, start:end, :]
            vc = v_bh[:, start:end, :]
            wc = w_bh[:, start:end, :]
            ac = a_bh[:, start:end]
            vmc = vm_bh[:, start:end]
            if not bool(vmc.all().item()):
                yc_list: list[Tensor] = []
                for t in range(C):
                    s_dec = state * wc[:, t, :].unsqueeze(1)
                    kt = kc[:, t, :]
                    vt = vc[:, t, :]
                    if use_delta:
                        old_v = torch.bmm(s_dec, kt.unsqueeze(2)).squeeze(2)
                        u_t = ac[:, t].unsqueeze(1) * (vt - old_v)
                        s_cand = torch.baddbmm(s_dec, u_t.unsqueeze(2), kt.unsqueeze(1))
                    else:
                        s_cand = torch.baddbmm(s_dec, vt.unsqueeze(2), kt.unsqueeze(1))
                    state = s_cand * vmc[:, t].view(BH, 1, 1)
                    yc_list.append(torch.bmm(state, rc[:, t, :].unsqueeze(2)).squeeze(2))
                y_chunks.append(torch.stack(yc_list, dim=1))
                continue

            log_w = torch.log(wc.clamp_min(1e-6))
            G = torch.cumsum(log_w, dim=1)
            decay_from_start = torch.exp(G)
            use_3d_c = assume_3d_safe or ((C <= 16) and bool(((G[:, 0, :] - G[:, -1, :]).max() < 60.0).item()))
            if use_3d_c:
                tril_f = tril_f_full if C == c_full else tril_f_full[:, :C, :C]
                strict_f = strict_f_full if C == c_full else strict_f_full[:, :C, :C]
                I_eye = eye_full if C == c_full else eye_full[:, :C, :C]
                G_ref = 0.5 * (G[:, :1, :] + G[:, -1:, :])
                G_shift = G - G_ref
                exp_pos = torch.exp(G_shift)
                k_neg = kc * torch.exp(-G_shift)
                if use_delta:
                    prev_read = torch.bmm(kc * decay_from_start, state.transpose(1, 2))
                    K_gram = torch.bmm(kc * exp_pos, k_neg.transpose(1, 2)) * strict_f
                    U = torch.linalg.solve_triangular(
                        I_eye + ac[:, :, None] * K_gram,
                        ac[:, :, None] * (vc - prev_read),
                        upper=False,
                        unitriangular=True,
                    )
                else:
                    U = vc
                y_init = torch.bmm(rc * decay_from_start, state.transpose(1, 2))
                RK_gram = torch.bmm(rc * exp_pos, k_neg.transpose(1, 2)) * tril_f
                y_chunks.append(y_init + torch.bmm(RK_gram, U))
                k_to_end = kc * torch.exp(G[:, -1:, :] - G)
            else:
                tril_mask = tril_full if C == c_full else tril_full[:C, :C]
                strict_mask = strict_full if C == c_full else strict_full[:C, :C]
                I_eye = eye_full if C == c_full else eye_full[:, :C, :C]
                dG = (G[:, :, None, :] - G[:, None, :, :]).masked_fill(~tril_mask[None, :, :, None], 0.0)
                D_tril = torch.exp(dG) * tril_mask[None, :, :, None].to(r_hat.dtype)
                if use_delta:
                    prev_read = torch.bmm(kc * decay_from_start, state.transpose(1, 2))
                    D_strict = D_tril * strict_mask[None, :, :, None].to(r_hat.dtype)
                    K_gram = (D_strict * kc[:, :, None, :] * kc[:, None, :, :]).sum(dim=-1)
                    U = torch.linalg.solve_triangular(
                        I_eye + ac[:, :, None] * K_gram,
                        ac[:, :, None] * (vc - prev_read),
                        upper=False,
                        unitriangular=True,
                    )
                else:
                    U = vc
                y_init = torch.bmm(rc * decay_from_start, state.transpose(1, 2))
                RK_gram = (D_tril * rc[:, :, None, :] * kc[:, None, :, :]).sum(dim=-1)
                y_chunks.append(y_init + torch.bmm(RK_gram, U))
                k_to_end = kc * D_tril[:, -1, :, :]
            state = torch.baddbmm(state * decay_from_start[:, -1, :].unsqueeze(1), U.transpose(1, 2), k_to_end)
        y_mem_all = torch.cat(y_chunks, dim=1)
        y = (y_mem_all + y_bonus) * vm_bh[:, :, None]
        return y.reshape(B, H, L, dh).permute(0, 2, 1, 3), state.reshape(B, H, dh, dh)

    # --- Batched Chunkwise-WY path (all intra-chunk math & triangular solves in ONE batched shot) ---
    C = min(chunk_size, L)
    pad = (C - (L % C)) % C
    L_pad = L + pad
    N = L_pad // C
    BN = BH * N

    if pad > 0:
        rc = F.pad(r_bh, (0, 0, 0, pad)).reshape(BN, C, dh)
        kc = F.pad(k_bh, (0, 0, 0, pad)).reshape(BN, C, dh)
        vc = F.pad(v_bh, (0, 0, 0, pad)).reshape(BN, C, dh)
        wc = F.pad(w_bh, (0, 0, 0, pad), value=1.0).reshape(BN, C, dh)
        ac = F.pad(a_bh, (0, pad)).reshape(BN, C)
    else:
        rc = r_bh.reshape(BN, C, dh)
        kc = k_bh.reshape(BN, C, dh)
        vc = v_bh.reshape(BN, C, dh)
        wc = w_bh.reshape(BN, C, dh)
        ac = a_bh.reshape(BN, C)

    tril_mask, strict_mask, tril_f, strict_f, I_eye = _get_wy_basis(r_hat.device, r_hat.dtype, C)

    log_w = torch.log(wc.clamp_min(1e-6))
    G = torch.cumsum(log_w, dim=1)
    decay_from_start = torch.exp(G)

    use_3d_factor = assume_3d_safe or ((C <= 16) and bool(((G[:, 0, :] - G[:, -1, :]).max() < 60.0).item()))

    if use_3d_factor:
        G_ref = 0.5 * (G[:, :1, :] + G[:, -1:, :])
        G_shift = G - G_ref
        exp_pos = torch.exp(G_shift)
        k_neg = kc * torch.exp(-G_shift)
        if use_delta:
            K_gram = torch.bmm(kc * exp_pos, k_neg.transpose(1, 2)) * strict_f
        RK_gram = torch.bmm(rc * exp_pos, k_neg.transpose(1, 2)) * tril_f
        k_to_end = kc * torch.exp(G[:, -1:, :] - G)
    else:
        dG = (G[:, :, None, :] - G[:, None, :, :]).masked_fill(~tril_mask[None, :, :, None], 0.0)
        D_tril = torch.exp(dG) * tril_mask[None, :, :, None].to(r_hat.dtype)
        if use_delta:
            D_strict = D_tril * strict_mask[None, :, :, None].to(r_hat.dtype)
            K_gram = (D_strict * kc[:, :, None, :] * kc[:, None, :, :]).sum(dim=-1)
        RK_gram = (D_tril * rc[:, :, None, :] * kc[:, None, :, :]).sum(dim=-1)
        k_to_end = kc * D_tril[:, -1, :, :]

    decay_end = decay_from_start[:, -1, :]
    r_dec = rc * decay_from_start

    # Maintain transposed state S^T [BH, dh, dh] so every bmm(W, S^T) and bmm(r_dec, S^T) is transpose-free.
    state_t = (
        r_hat.new_zeros((BH, dh, dh))
        if init_state is None
        else init_state.to(device=r_hat.device, dtype=r_hat.dtype).reshape(BH, dh, dh).transpose(1, 2)
    )

    if N == 1:
        if use_delta:
            A_mat = I_eye + ac[:, :, None] * K_gram
            if init_state is None:
                U_all = torch.linalg.solve_triangular(A_mat, ac[:, :, None] * vc, upper=False, unitriangular=True)
            else:
                prev_read = torch.bmm(kc * decay_from_start, state_t)
                U_all = torch.linalg.solve_triangular(
                    A_mat, ac[:, :, None] * (vc - prev_read), upper=False, unitriangular=True
                )
        else:
            U_all = vc

        if init_state is None:
            y_mem = torch.bmm(RK_gram, U_all)
            state_t = torch.bmm(k_to_end.transpose(1, 2), U_all)
        else:
            y_mem = torch.bmm(r_dec, state_t) + torch.bmm(RK_gram, U_all)
            state_t = torch.baddbmm(state_t * decay_end.unsqueeze(2), k_to_end.transpose(1, 2), U_all)
        if has_invalid:
            assert vm_bh is not None
            state_t = state_t * vm_bh[:, L - 1].view(BH, 1, 1)
    else:
        if has_invalid:
            assert vm_bh is not None
            end_indices = [min((c + 1) * C, L) - 1 for c in range(N)]
            vm_end_chunks = vm_bh[:, end_indices].unbind(1)
        else:
            vm_end_chunks = None

        dec_chunks = decay_end.reshape(BH, N, dh).unbind(1)
        if use_delta:
            k_dec = kc * decay_from_start
            A_mat = I_eye + ac[:, :, None] * K_gram
            rhs_both = torch.cat([ac[:, :, None] * vc, ac[:, :, None] * k_dec], dim=-1)
            sol_both = torch.linalg.solve_triangular(A_mat, rhs_both, upper=False, unitriangular=True)
            U_v, W_k = sol_both.split(dh, dim=-1)

            U_v_chunks = U_v.reshape(BH, N, C, dh).unbind(1)
            W_k_chunks = W_k.reshape(BH, N, C, dh).unbind(1)
            kte_chunks = k_to_end.reshape(BH, N, C, dh).unbind(1)

            states_t: list[Tensor] = []
            U_list: list[Tensor] = []
            for c in range(N):
                states_t.append(state_t)
                if c == 0 and init_state is None:
                    U_c = U_v_chunks[0]
                    state_t = torch.bmm(kte_chunks[0].transpose(1, 2), U_c)
                else:
                    U_c = U_v_chunks[c] - torch.bmm(W_k_chunks[c], state_t)
                    state_t = torch.baddbmm(state_t * dec_chunks[c].unsqueeze(2), kte_chunks[c].transpose(1, 2), U_c)
                U_list.append(U_c)
                if vm_end_chunks is not None:
                    state_t = state_t * vm_end_chunks[c].view(BH, 1, 1)

            S_t_all = torch.stack(states_t, dim=1).reshape(BN, dh, dh)
            U_all = torch.stack(U_list, dim=1).reshape(BN, C, dh)
        else:
            delta_S_chunks = torch.bmm(k_to_end.transpose(1, 2), vc).reshape(BH, N, dh, dh).unbind(1)
            states_t = []
            for c in range(N):
                states_t.append(state_t)
                if c == 0 and init_state is None:
                    state_t = delta_S_chunks[0]
                else:
                    state_t = state_t * dec_chunks[c].unsqueeze(2) + delta_S_chunks[c]
                if vm_end_chunks is not None:
                    state_t = state_t * vm_end_chunks[c].view(BH, 1, 1)
            S_t_all = torch.stack(states_t, dim=1).reshape(BN, dh, dh)
            U_all = vc

        y_mem = (torch.bmm(r_dec, S_t_all) + torch.bmm(RK_gram, U_all)).reshape(BH, L_pad, dh)
        if pad > 0:
            y_mem = y_mem[:, :L, :]

    if pad > 0 and N == 1:
        y_mem = y_mem[:, :L, :]

    y = y_mem + y_bonus
    if has_invalid:
        assert vm_bh is not None
        y = y * vm_bh[:, :, None]
    return y.reshape(B, H, L, dh).permute(0, 2, 1, 3), state_t.transpose(1, 2).reshape(B, H, dh, dh)


def _wkv7_chunkwise_decoupled(
    r_hat: Tensor,      # [B, L, H, dh]
    k_hat: Tensor,      # [B, L, H, dh]
    v: Tensor,          # [B, L, H, dh]
    kap_hat: Tensor,    # [B, L, H, dh]
    w: Tensor,          # [B, L, H, dh]
    a: Tensor,          # [B, L, H]
    bonus: Tensor,      # [H, dh]
    valid_mask: Tensor, # [B, L] bool
    *,
    chunk_size: int = 16,
    init_state: Tensor | None = None,  # [B, H, dh, dh]
    all_valid: bool | None = None,
    has_reset: bool | None = None,
    assume_3d_safe: bool = False,
) -> tuple[Tensor, Tensor]:
    """Exact Batched Chunkwise-WY recurrence for decoupled-key WKV-7 (``kappa != k``, ``write_scale='iclr'``)."""
    B, L, H, dh = r_hat.shape
    BH = B * H
    if L == 0:
        state = (
            r_hat.new_zeros((B, H, dh, dh))
            if init_state is None
            else init_state.to(device=r_hat.device, dtype=r_hat.dtype).reshape(B, H, dh, dh)
        )
        return r_hat.new_empty((B, 0, H, dh)), state

    has_invalid = (not all_valid) if all_valid is not None else (not bool(valid_mask.all().item()))
    if has_reset is None:
        has_reset = has_invalid and (L > 1) and bool((~valid_mask[:, :-1] & valid_mask[:, 1:]).any().item())

    bonus_bh = bonus[None, :, :].expand(B, H, dh).reshape(BH, 1, dh)

    if has_invalid:
        vm_f = valid_mask.to(dtype=r_hat.dtype)
        vm_4 = vm_f[:, :, None, None]
        r_bh = (r_hat * vm_4).permute(0, 2, 1, 3).reshape(BH, L, dh)
        k_bh = (k_hat * vm_4).permute(0, 2, 1, 3).reshape(BH, L, dh)
        kap_bh = (kap_hat * vm_4).permute(0, 2, 1, 3).reshape(BH, L, dh)
        v_bh = (v * vm_4).permute(0, 2, 1, 3).reshape(BH, L, dh)
        w_bh = torch.where(valid_mask[:, :, None, None], w, 1.0).permute(0, 2, 1, 3).reshape(BH, L, dh)
        a_bh = (a * vm_f[:, :, None]).permute(0, 2, 1).reshape(BH, L)
        vm_bh = vm_f[:, None, :].expand(B, H, L).reshape(BH, L)
    else:
        r_bh = r_hat.permute(0, 2, 1, 3).reshape(BH, L, dh)
        k_bh = k_hat.permute(0, 2, 1, 3).reshape(BH, L, dh)
        kap_bh = kap_hat.permute(0, 2, 1, 3).reshape(BH, L, dh)
        v_bh = v.permute(0, 2, 1, 3).reshape(BH, L, dh)
        w_bh = w.permute(0, 2, 1, 3).reshape(BH, L, dh)
        a_bh = a.permute(0, 2, 1).reshape(BH, L)
        vm_bh = None

    y_bonus = ((bonus_bh * r_bh) * k_bh).sum(dim=-1, keepdim=True) * v_bh

    if has_reset:
        assert vm_bh is not None
        if init_state is None:
            state = r_hat.new_zeros((BH, dh, dh))
        else:
            state = init_state.to(device=r_hat.device, dtype=r_hat.dtype).reshape(BH, dh, dh)
        c_full = min(chunk_size, L)
        tril_full, strict_full, tril_f_full, strict_f_full, eye_full = _get_wy_basis(r_hat.device, r_hat.dtype, c_full)
        y_chunks: list[Tensor] = []
        for start in range(0, L, chunk_size):
            end = min(start + chunk_size, L)
            C = end - start
            rc = r_bh[:, start:end, :]
            kc = k_bh[:, start:end, :]
            kapc = kap_bh[:, start:end, :]
            vc = v_bh[:, start:end, :]
            wc = w_bh[:, start:end, :]
            ac = a_bh[:, start:end]
            vmc = vm_bh[:, start:end]
            if not bool(vmc.all().item()):
                yc_list: list[Tensor] = []
                for t in range(C):
                    s_dec = state * wc[:, t, :].unsqueeze(1)
                    kt = kc[:, t, :]
                    kapt = kapc[:, t, :]
                    vt = vc[:, t, :]
                    at = ac[:, t].unsqueeze(1)
                    old_v = torch.bmm(s_dec, kapt.unsqueeze(2)).squeeze(2)
                    s_cand = torch.baddbmm(
                        torch.baddbmm(s_dec, (at * old_v).unsqueeze(2), kapt.unsqueeze(1), alpha=-1.0),
                        (at * vt).unsqueeze(2),
                        kt.unsqueeze(1),
                    )
                    state = s_cand * vmc[:, t].view(BH, 1, 1)
                    yc_list.append(torch.bmm(state, rc[:, t, :].unsqueeze(2)).squeeze(2))
                y_chunks.append(torch.stack(yc_list, dim=1))
                continue

            log_w = torch.log(wc.clamp_min(1e-6))
            G = torch.cumsum(log_w, dim=1)
            decay_from_start = torch.exp(G)
            W_val = ac[:, :, None] * vc
            prev_read = torch.bmm(kapc * decay_from_start, state.transpose(1, 2))
            y_init = torch.bmm(rc * decay_from_start, state.transpose(1, 2))
            use_3d_c = assume_3d_safe or ((C <= 16) and bool(((G[:, 0, :] - G[:, -1, :]).max() < 60.0).item()))
            if use_3d_c:
                tril_f = tril_f_full if C == c_full else tril_f_full[:, :C, :C]
                strict_f = strict_f_full if C == c_full else strict_f_full[:, :C, :C]
                I_eye = eye_full if C == c_full else eye_full[:, :C, :C]
                G_ref = 0.5 * (G[:, :1, :] + G[:, -1:, :])
                G_shift = G - G_ref
                exp_pos = torch.exp(G_shift)
                exp_neg = torch.exp(-G_shift)
                kap_pos = kapc * exp_pos
                kap_neg = kapc * exp_neg
                k_neg = kc * exp_neg
                r_pos = rc * exp_pos
                M_kk = torch.bmm(kap_pos, kap_neg.transpose(1, 2)) * strict_f
                M_kw = torch.bmm(kap_pos, k_neg.transpose(1, 2)) * strict_f
                U_erase = torch.linalg.solve_triangular(
                    I_eye + ac[:, :, None] * M_kk,
                    ac[:, :, None] * (prev_read + torch.bmm(M_kw, W_val)),
                    upper=False,
                    unitriangular=True,
                )
                M_rk = torch.bmm(r_pos, k_neg.transpose(1, 2)) * tril_f
                M_rkap = torch.bmm(r_pos, kap_neg.transpose(1, 2)) * tril_f
                y_chunks.append(y_init + torch.bmm(M_rk, W_val) - torch.bmm(M_rkap, U_erase))
                dec_to_end = torch.exp(G[:, -1:, :] - G)
                k_to_end = kc * dec_to_end
                kap_to_end = kapc * dec_to_end
            else:
                tril_mask = tril_full if C == c_full else tril_full[:C, :C]
                strict_mask = strict_full if C == c_full else strict_full[:C, :C]
                I_eye = eye_full if C == c_full else eye_full[:, :C, :C]
                dG = (G[:, :, None, :] - G[:, None, :, :]).masked_fill(~tril_mask[None, :, :, None], 0.0)
                D_tril = torch.exp(dG) * tril_mask[None, :, :, None].to(r_hat.dtype)
                D_strict = D_tril * strict_mask[None, :, :, None].to(r_hat.dtype)
                M_kk = (D_strict * kapc[:, :, None, :] * kapc[:, None, :, :]).sum(dim=-1)
                M_kw = (D_strict * kapc[:, :, None, :] * kc[:, None, :, :]).sum(dim=-1)
                U_erase = torch.linalg.solve_triangular(
                    I_eye + ac[:, :, None] * M_kk,
                    ac[:, :, None] * (prev_read + torch.bmm(M_kw, W_val)),
                    upper=False,
                    unitriangular=True,
                )
                M_rk = (D_tril * rc[:, :, None, :] * kc[:, None, :, :]).sum(dim=-1)
                M_rkap = (D_tril * rc[:, :, None, :] * kapc[:, None, :, :]).sum(dim=-1)
                y_chunks.append(y_init + torch.bmm(M_rk, W_val) - torch.bmm(M_rkap, U_erase))
                k_to_end = kc * D_tril[:, -1, :, :]
                kap_to_end = kapc * D_tril[:, -1, :, :]
            state = torch.baddbmm(
                torch.baddbmm(state * decay_from_start[:, -1, :].unsqueeze(1), W_val.transpose(1, 2), k_to_end),
                U_erase.transpose(1, 2),
                kap_to_end,
                alpha=-1.0,
            )
        y_mem_all = torch.cat(y_chunks, dim=1)
        y = (y_mem_all + y_bonus) * vm_bh[:, :, None]
        return y.reshape(B, H, L, dh).permute(0, 2, 1, 3), state.reshape(B, H, dh, dh)

    # --- Batched Chunkwise-WY path for decoupled kappa != k ---
    C = min(chunk_size, L)
    pad = (C - (L % C)) % C
    L_pad = L + pad
    N = L_pad // C
    BN = BH * N

    if pad > 0:
        rc = F.pad(r_bh, (0, 0, 0, pad)).reshape(BN, C, dh)
        kc = F.pad(k_bh, (0, 0, 0, pad)).reshape(BN, C, dh)
        kapc = F.pad(kap_bh, (0, 0, 0, pad)).reshape(BN, C, dh)
        vc = F.pad(v_bh, (0, 0, 0, pad)).reshape(BN, C, dh)
        wc = F.pad(w_bh, (0, 0, 0, pad), value=1.0).reshape(BN, C, dh)
        ac = F.pad(a_bh, (0, pad)).reshape(BN, C)
    else:
        rc = r_bh.reshape(BN, C, dh)
        kc = k_bh.reshape(BN, C, dh)
        kapc = kap_bh.reshape(BN, C, dh)
        vc = v_bh.reshape(BN, C, dh)
        wc = w_bh.reshape(BN, C, dh)
        ac = a_bh.reshape(BN, C)

    tril_mask, strict_mask, tril_f, strict_f, I_eye = _get_wy_basis(r_hat.device, r_hat.dtype, C)

    log_w = torch.log(wc.clamp_min(1e-6))
    G = torch.cumsum(log_w, dim=1)
    decay_from_start = torch.exp(G)
    W_val = ac[:, :, None] * vc

    use_3d_factor = assume_3d_safe or ((C <= 16) and bool(((G[:, 0, :] - G[:, -1, :]).max() < 60.0).item()))

    if use_3d_factor:
        G_ref = 0.5 * (G[:, :1, :] + G[:, -1:, :])
        G_shift = G - G_ref
        exp_pos = torch.exp(G_shift)
        exp_neg = torch.exp(-G_shift)
        kap_pos = kapc * exp_pos
        kap_neg = kapc * exp_neg
        k_neg = kc * exp_neg
        r_pos = rc * exp_pos

        M_kk = torch.bmm(kap_pos, kap_neg.transpose(1, 2)) * strict_f
        M_kw = torch.bmm(kap_pos, k_neg.transpose(1, 2)) * strict_f
        M_rk = torch.bmm(r_pos, k_neg.transpose(1, 2)) * tril_f
        M_rkap = torch.bmm(r_pos, kap_neg.transpose(1, 2)) * tril_f
        dec_to_end = torch.exp(G[:, -1:, :] - G)
        k_to_end = kc * dec_to_end
        kap_to_end = kapc * dec_to_end
    else:
        dG = (G[:, :, None, :] - G[:, None, :, :]).masked_fill(~tril_mask[None, :, :, None], 0.0)
        D_tril = torch.exp(dG) * tril_mask[None, :, :, None].to(r_hat.dtype)
        D_strict = D_tril * strict_mask[None, :, :, None].to(r_hat.dtype)

        M_kk = (D_strict * kapc[:, :, None, :] * kapc[:, None, :, :]).sum(dim=-1)
        M_kw = (D_strict * kapc[:, :, None, :] * kc[:, None, :, :]).sum(dim=-1)
        M_rk = (D_tril * rc[:, :, None, :] * kc[:, None, :, :]).sum(dim=-1)
        M_rkap = (D_tril * rc[:, :, None, :] * kapc[:, None, :, :]).sum(dim=-1)
        k_to_end = kc * D_tril[:, -1, :, :]
        kap_to_end = kapc * D_tril[:, -1, :, :]

    decay_end = decay_from_start[:, -1, :]
    r_dec = rc * decay_from_start
    A_mat = I_eye + ac[:, :, None] * M_kk
    intra_kw = ac[:, :, None] * torch.bmm(M_kw, W_val)

    state_t = (
        r_hat.new_zeros((BH, dh, dh))
        if init_state is None
        else init_state.to(device=r_hat.device, dtype=r_hat.dtype).reshape(BH, dh, dh).transpose(1, 2)
    )

    if N == 1:
        if init_state is None:
            U_erase_all = torch.linalg.solve_triangular(A_mat, intra_kw, upper=False, unitriangular=True)
            y_mem = torch.bmm(M_rk, W_val) - torch.bmm(M_rkap, U_erase_all)
            state_t = torch.baddbmm(
                torch.bmm(k_to_end.transpose(1, 2), W_val),
                kap_to_end.transpose(1, 2),
                U_erase_all,
                alpha=-1.0,
            )
        else:
            prev_read = torch.bmm(kapc * decay_from_start, state_t)
            U_erase_all = torch.linalg.solve_triangular(
                A_mat, intra_kw + ac[:, :, None] * prev_read, upper=False, unitriangular=True
            )
            y_mem = torch.bmm(r_dec, state_t) + torch.bmm(M_rk, W_val) - torch.bmm(M_rkap, U_erase_all)
            state_t = torch.baddbmm(
                torch.baddbmm(state_t * decay_end.unsqueeze(2), k_to_end.transpose(1, 2), W_val),
                kap_to_end.transpose(1, 2),
                U_erase_all,
                alpha=-1.0,
            )
        if has_invalid:
            assert vm_bh is not None
            state_t = state_t * vm_bh[:, L - 1].view(BH, 1, 1)
        if pad > 0:
            y_mem = y_mem[:, :L, :]
    else:
        kap_dec = kapc * decay_from_start
        rhs_both = torch.cat([intra_kw, ac[:, :, None] * kap_dec], dim=-1)
        sol_both = torch.linalg.solve_triangular(A_mat, rhs_both, upper=False, unitriangular=True)
        U0, W_kap = sol_both.split(dh, dim=-1)

        if has_invalid:
            assert vm_bh is not None
            end_indices = [min((c + 1) * C, L) - 1 for c in range(N)]
            vm_end_chunks = vm_bh[:, end_indices].unbind(1)
        else:
            vm_end_chunks = None

        U0_chunks = U0.reshape(BH, N, C, dh).unbind(1)
        W_kap_chunks = W_kap.reshape(BH, N, C, dh).unbind(1)
        dec_chunks = decay_end.reshape(BH, N, dh).unbind(1)
        kap_te_chunks = kap_to_end.reshape(BH, N, C, dh).unbind(1)
        # Precompute additive write delta_S_w = k_to_end^T @ W_val across all chunks in ONE bmm!
        delta_Sw_chunks = torch.bmm(k_to_end.transpose(1, 2), W_val).reshape(BH, N, dh, dh).unbind(1)

        states_t: list[Tensor] = []
        U_erase_list: list[Tensor] = []
        for c in range(N):
            states_t.append(state_t)
            if c == 0 and init_state is None:
                U_e = U0_chunks[0]
                state_t = torch.baddbmm(delta_Sw_chunks[0], kap_te_chunks[0].transpose(1, 2), U_e, alpha=-1.0)
            else:
                U_e = U0_chunks[c] + torch.bmm(W_kap_chunks[c], state_t)
                state_t = torch.baddbmm(
                    state_t * dec_chunks[c].unsqueeze(2) + delta_Sw_chunks[c],
                    kap_te_chunks[c].transpose(1, 2),
                    U_e,
                    alpha=-1.0,
                )
            U_erase_list.append(U_e)
            if vm_end_chunks is not None:
                state_t = state_t * vm_end_chunks[c].view(BH, 1, 1)

        S_t_all = torch.stack(states_t, dim=1).reshape(BN, dh, dh)
        U_erase_all = torch.stack(U_erase_list, dim=1).reshape(BN, C, dh)
        y_mem = (
            torch.bmm(r_dec, S_t_all) + torch.bmm(M_rk, W_val) - torch.bmm(M_rkap, U_erase_all)
        ).reshape(BH, L_pad, dh)
        if pad > 0:
            y_mem = y_mem[:, :L, :]

    y = y_mem + y_bonus
    if has_invalid:
        assert vm_bh is not None
        y = y * vm_bh[:, :, None]
    return y.reshape(B, H, L, dh).permute(0, 2, 1, 3), state_t.transpose(1, 2).reshape(B, H, dh, dh)


def wkv7_recurrence(
    r: Tensor,
    k: Tensor,
    v: Tensor,
    kappa: Tensor,
    w: Tensor,
    a: Tensor,
    bonus: Tensor,
    valid_mask: Tensor,
    *,
    use_delta: bool = True,
    is_spike: bool = False,
    write_scale: str = "iclr",
    return_state_stats: bool = False,
    chunk_size: int = 16,
    init_state: Tensor | None = None,
    return_final_state: bool = False,
    all_valid: bool | None = None,
    has_reset: bool | None = None,
    assume_3d_safe: bool = False,
) -> tuple[Tensor, dict[str, float] | None] | tuple[Tensor, dict[str, float] | None, Tensor]:
    """Causal matrix-state WKV-7 recurrence over sequence length ``L``.

    Uses exact Batched Chunkwise-WY (``chunk_size=16``) whenever ``write_scale == 'iclr'``
    and per-step state diagnostics are not requested, plus a zero-sync ``L == 1`` fast path
    for autoregressive decoding. Supports persistent state carry-over via ``init_state`` and
    ``return_final_state``.
    """
    B, L, H, dh = r.shape
    r_hat = unit_norm_vec(r, is_spike=is_spike)
    k_hat = unit_norm_vec(k, is_spike=is_spike)

    if (not return_state_stats) and L == 1:
        tied_kappa = (kappa is k) or (not use_delta)
        kap_hat = k_hat if tied_kappa else unit_norm_vec(kappa, is_spike=is_spike)
        eff_all_valid = bool(all_valid) if all_valid is not None else False
        y, final_state = _wkv7_step_single(
            r_hat,
            k_hat,
            v,
            kap_hat,
            w,
            a,
            bonus,
            valid_mask,
            use_delta=use_delta,
            tied_kappa=tied_kappa,
            write_scale=write_scale,
            init_state=init_state,
            all_valid=eff_all_valid,
        )
        return (y, None, final_state) if return_final_state else (y, None)

    if (not return_state_stats) and (write_scale == "iclr") and (chunk_size > 1):
        if (kappa is k) or (not use_delta):
            y, final_state = _wkv7_chunkwise_tied(
                r_hat,
                k_hat,
                v,
                w,
                a,
                bonus,
                valid_mask,
                use_delta=use_delta,
                chunk_size=chunk_size,
                init_state=init_state,
                all_valid=all_valid,
                has_reset=has_reset,
                assume_3d_safe=assume_3d_safe,
            )
            return (y, None, final_state) if return_final_state else (y, None)
        kap_hat = unit_norm_vec(kappa, is_spike=is_spike)
        y, final_state = _wkv7_chunkwise_decoupled(
            r_hat,
            k_hat,
            v,
            kap_hat,
            w,
            a,
            bonus,
            valid_mask,
            chunk_size=chunk_size,
            init_state=init_state,
            all_valid=all_valid,
            has_reset=has_reset,
            assume_3d_safe=assume_3d_safe,
        )
        return (y, None, final_state) if return_final_state else (y, None)

    kap_hat = k_hat if (kappa is k) else unit_norm_vec(kappa, is_spike=is_spike)

    BH = B * H
    r_steps = r_hat.permute(1, 0, 2, 3).reshape(L, BH, dh).unbind(0)
    k_steps = k_hat.permute(1, 0, 2, 3).reshape(L, BH, dh).unbind(0)
    v_steps = v.permute(1, 0, 2, 3).reshape(L, BH, dh).unbind(0)
    kap_steps = kap_hat.permute(1, 0, 2, 3).reshape(L, BH, dh).unbind(0)
    w_steps = w.permute(1, 0, 2, 3).reshape(L, BH, dh).unbind(0)
    a_steps = a.permute(1, 0, 2).reshape(L, BH, 1).unbind(0)
    vm_f_all = valid_mask.to(dtype=r.dtype).permute(1, 0).unsqueeze(2).expand(L, B, H).reshape(L, BH, 1)
    vm_steps = vm_f_all.unbind(0)
    vm_bool_steps = valid_mask.unbind(1)
    bonus_bh = bonus[None, :, :].expand(B, H, dh).reshape(BH, dh)

    if init_state is None:
        state = r.new_zeros((BH, dh, dh))
    else:
        state = init_state.to(device=r.device, dtype=r.dtype).reshape(BH, dh, dh)
    outputs: list[Tensor] = []

    frob_sum = 0.0
    abs_max = 0.0
    valid_steps = 0.0

    for t in range(L):
        rt = r_steps[t]
        kt = k_steps[t]
        vt = v_steps[t]
        kapt = kap_steps[t]
        wt = w_steps[t]
        at = a_steps[t]
        vm_f = vm_steps[t]

        s_dec = state * wt.unsqueeze(1)
        if use_delta:
            old_v = torch.bmm(s_dec, kapt.unsqueeze(2)).squeeze(2)
            erase_lhs = (at * old_v).unsqueeze(2)
            write_lhs = (at * vt if write_scale == "iclr" else vt).unsqueeze(2)
            s_cand = torch.baddbmm(
                torch.baddbmm(s_dec, erase_lhs, kapt.unsqueeze(1), alpha=-1.0),
                write_lhs,
                kt.unsqueeze(1),
            )
        else:
            s_cand = torch.baddbmm(s_dec, vt.unsqueeze(2), kt.unsqueeze(1))

        state = s_cand * vm_f.unsqueeze(2)
        y_mem = torch.bmm(state, rt.unsqueeze(2)).squeeze(2)
        b_coeff = ((bonus_bh * rt) * kt).sum(dim=-1, keepdim=True)
        yt = (y_mem + b_coeff * vt) * vm_f
        outputs.append(yt)

        if return_state_stats:
            with torch.no_grad():
                vmt = vm_bool_steps[t]
                n_v = float(vmt.sum().item())
                if n_v > 0:
                    valid_state = state.view(B, H, dh, dh)[vmt]
                    frob_sum += float(valid_state.square().sum(dim=(-2, -1)).sqrt().mean(dim=-1).sum().item())
                    abs_max = max(abs_max, float(valid_state.abs().max().item()))
                    valid_steps += n_v

    y = torch.stack(outputs, dim=0).reshape(L, B, H, dh).permute(1, 0, 2, 3)
    stats = None
    if return_state_stats:
        with torch.no_grad():
            vm_h = valid_mask[:, :, None].expand(B, L, H)
            vm_hd = valid_mask[:, :, None, None].expand(B, L, H, dh)
            a_v = a[vm_h]
            w_v = w[vm_hd]
            kap_empty = (kappa.abs().sum(dim=-1) == 0)[vm_h]
            k_empty = (k.abs().sum(dim=-1) == 0)[vm_h]
            stats = {
                "w_mean": float(w_v.mean().item()) if w_v.numel() else 0.0,
                "a_mean": float(a_v.mean().item()) if a_v.numel() else 0.0,
                "a_neg_eig_frac": float((a_v > 1.0).float().mean().item()) if a_v.numel() else 0.0,
                "state_frob_mean": frob_sum / max(valid_steps, 1.0),
                "state_abs_max": abs_max,
                "kappa_empty_frac": float(kap_empty.float().mean().item()) if kap_empty.numel() else 0.0,
                "k_empty_frac": float(k_empty.float().mean().item()) if k_empty.numel() else 0.0,
            }
    if return_final_state:
        return y, stats, state.reshape(B, H, dh, dh)
    return y, stats


def token_shift_1step(
    x: Tensor,
    valid_mask: Tensor,
    mix: Tensor,
    prev_x: Tensor | None = None,
    *,
    all_valid: bool = False,
    invalid_mask: Tensor | None = None,
) -> Tensor:
    """Causal 1-step linear interpolation ``x_t + mix * (x_{t-1} - x_t)`` (``x_{-1} = prev_x or 0``)."""
    L = x.shape[1]
    if L == 0:
        return x
    if prev_x is None:
        prev = F.pad(x[:, :-1, :], (0, 0, 1, 0))
    elif L == 1:
        prev = prev_x.to(device=x.device, dtype=x.dtype).unsqueeze(1)
    else:
        prev = torch.cat((prev_x.to(device=x.device, dtype=x.dtype).unsqueeze(1), x[:, :-1, :]), dim=1)
    out = x + mix[None, None, :] * (prev - x)
    if all_valid:
        return out
    inv = invalid_mask if invalid_mask is not None else ~valid_mask[:, :, None]
    return out.masked_fill(inv, 0.0)


def last_valid_token(x: Tensor, valid_mask: Tensor, *, all_valid: bool = False) -> Tensor:
    """Extract the final step ``x[:, -1, :]`` zeroed whenever ``valid_mask[:, -1]`` is False."""
    if x.shape[1] == 0:
        return x.new_zeros((x.shape[0], x.shape[2]))
    if all_valid:
        return x[:, -1, :]
    return x[:, -1, :].masked_fill(~valid_mask[:, -1:], 0.0)


class PolarWKV7(nn.Module):
    """Spiking or continuous RWKV-7 Time-Mixing block with spectral-stable Delta Rule."""

    def __init__(
        self,
        width: int,
        heads: int = 4,
        *,
        mode: str = "signed",
        rk_mode: str | None = None,
        r_mode: str | None = None,
        k_mode: str | None = None,
        v_mode: str | None = None,
        o_mode: str | None = None,
        surrogate: str = "atan",
        surr_alpha: float = 2.0,
        use_delta: bool = True,
        decouple_kappa: bool = False,
        use_token_shift: bool = True,
        a_max: float = 2.0,
        lora_rank: int = 16,
        rk_per_channel: bool = False,
        ch_balance_weight: float = 0.0,
        steps: int = 1,
        rk_steps: int | None = None,
        vo_steps: int | None = None,
        use_v_first: bool = False,
        use_out_gate: bool = False,
    ) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width ({width}) must be divisible by heads ({heads})")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.mode = mode
        base_rk = rk_mode if rk_mode is not None else mode
        self.rk_mode = base_rk
        self.r_mode = r_mode if r_mode is not None else base_rk
        self.k_mode = k_mode if k_mode is not None else base_rk
        self.v_mode = v_mode if v_mode is not None else mode
        self.o_mode = o_mode if o_mode is not None else self.v_mode
        self.use_delta = use_delta
        self.decouple_kappa = decouple_kappa and use_delta
        self.use_token_shift = use_token_shift
        self.a_max = float(a_max)
        self.rk_per_channel = bool(rk_per_channel)
        self.ch_balance_weight = float(ch_balance_weight)
        self.steps = int(steps)
        self.rk_steps = int(rk_steps) if rk_steps is not None else int(steps)
        self.vo_steps = int(vo_steps) if vo_steps is not None else int(steps)
        self.use_v_first = bool(use_v_first)
        self.use_out_gate = bool(use_out_gate)
        self.is_spike = (self.r_mode != "continuous") or (self.k_mode != "continuous")

        if use_token_shift:
            self.mu_r = nn.Parameter(torch.full((width,), 0.25))
            self.mu_k = nn.Parameter(torch.full((width,), 0.25))
            self.mu_v = nn.Parameter(torch.full((width,), 0.25))
            self.mu_w = nn.Parameter(torch.full((width,), 0.25))
            self.mu_a = nn.Parameter(torch.full((width,), 0.25))
            if self.decouple_kappa:
                self.mu_kap = nn.Parameter(torch.full((width,), 0.25))
            else:
                self.register_parameter("mu_kap", None)
        else:
            for nm in ("mu_r", "mu_k", "mu_v", "mu_w", "mu_a", "mu_kap"):
                self.register_parameter(nm, None)

        self.proj_r = nn.Linear(width, width, bias=False)
        self.proj_k = nn.Linear(width, width, bias=False)
        self.proj_v = nn.Linear(width, width, bias=False)
        self.proj_kap = nn.Linear(width, width, bias=False) if self.decouple_kappa else None

        self.w_base = nn.Parameter(torch.full((width,), math.log(0.8 / 0.2)))
        self.w_down = nn.Linear(width, lora_rank, bias=False)
        self.w_up = nn.Linear(lora_rank, width, bias=False)
        nn.init.zeros_(self.w_up.weight)

        init_a_logit = math.log(0.25 / 0.75) if a_max > 1.0 else 0.0
        self.a_base = nn.Parameter(torch.full((heads,), init_a_logit))
        self.a_down = nn.Linear(width, lora_rank, bias=False)
        self.a_up = nn.Linear(lora_rank, heads, bias=False)
        nn.init.zeros_(self.a_up.weight)

        self.bonus = nn.Parameter(torch.full((heads, self.head_dim), 0.1))

        if self.use_v_first:
            self.v_res_base = nn.Parameter(torch.full((width,), -1.5))
            self.v_res_down = nn.Linear(width, lora_rank, bias=False)
            self.v_res_up = nn.Linear(lora_rank, width, bias=False)
            nn.init.zeros_(self.v_res_up.weight)
        else:
            self.register_parameter("v_res_base", None)
            self.v_res_down = None
            self.v_res_up = None

        if self.use_out_gate:
            self.g_base = nn.Parameter(torch.full((width,), 1.0))
            self.g_down = nn.Linear(width, lora_rank, bias=False)
            self.g_up = nn.Linear(lora_rank, width, bias=False)
            nn.init.zeros_(self.g_up.weight)
        else:
            self.register_parameter("g_base", None)
            self.g_down = None
            self.g_up = None

        self.out_gain = nn.Parameter(torch.ones(width))
        self.out_proj = nn.Linear(width, width, bias=False)

        vo_kw = dict(surrogate=surrogate, surr_alpha=surr_alpha, steps=self.vo_steps)
        rk_shape = (heads, self.head_dim) if self.rk_per_channel else (heads,)
        rk_kw = dict(surrogate=surrogate, surr_alpha=surr_alpha, steps=self.rk_steps, use_center_bias=self.rk_per_channel)
        self.r_quant = PolarSpikeQuantizer(self.r_mode, param_shape=rk_shape, norm="rms", **rk_kw)
        self.k_quant = PolarSpikeQuantizer(self.k_mode, param_shape=rk_shape, norm="rms", **rk_kw)
        self.v_quant = PolarSpikeQuantizer(self.v_mode, param_shape=(heads,), norm="std", **vo_kw)
        self.kap_quant = PolarSpikeQuantizer(self.k_mode, param_shape=rk_shape, norm="rms", **rk_kw) if self.decouple_kappa else None
        # When use_out_gate is enabled, y_norm is already per-head RMS-normalized so o_quant
        # skips re-standardizing across channels, allowing g_out -> 0 to genuinely silence tokens.
        o_norm = "none" if self.use_out_gate else "std"
        self.o_quant = PolarSpikeQuantizer(self.o_mode, param_shape=(), norm=o_norm, **vo_kw)

        self._init_weights()

    def _init_weights(self) -> None:
        for lin in (self.proj_r, self.proj_k, self.proj_v, self.out_proj):
            nn.init.normal_(lin.weight, mean=0.0, std=1.0 / math.sqrt(self.width))
        if self.proj_kap is not None:
            nn.init.normal_(self.proj_kap.weight, mean=0.0, std=1.0 / math.sqrt(self.width))
        nn.init.normal_(self.w_down.weight, mean=0.0, std=1.0 / math.sqrt(self.width))
        nn.init.normal_(self.a_down.weight, mean=0.0, std=1.0 / math.sqrt(self.width))
        if self.v_res_down is not None:
            nn.init.normal_(self.v_res_down.weight, mean=0.0, std=1.0 / math.sqrt(self.width))
        if self.g_down is not None:
            nn.init.normal_(self.g_down.weight, mean=0.0, std=1.0 / math.sqrt(self.width))

    def _shift(
        self,
        x: Tensor,
        valid_mask: Tensor,
        mix: Tensor | None,
        prev_x: Tensor | None = None,
        *,
        all_valid: bool = False,
        invalid_mask: Tensor | None = None,
    ) -> Tensor:
        if mix is None:
            return x
        return token_shift_1step(x, valid_mask, mix, prev_x=prev_x, all_valid=all_valid, invalid_mask=invalid_mask)

    def project_pre(
        self,
        s_in: Tensor,
        valid_mask: Tensor,
        *,
        v_first: Tensor | None = None,
        prev_s_in: Tensor | None = None,
        all_valid: bool = False,
        invalid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        B, L, D = s_in.shape
        H, dh = self.heads, self.head_dim
        xr = self._shift(s_in, valid_mask, self.mu_r, prev_s_in, all_valid=all_valid, invalid_mask=invalid_mask)
        xk = self._shift(s_in, valid_mask, self.mu_k, prev_s_in, all_valid=all_valid, invalid_mask=invalid_mask)
        xv = self._shift(s_in, valid_mask, self.mu_v, prev_s_in, all_valid=all_valid, invalid_mask=invalid_mask)
        xw = self._shift(s_in, valid_mask, self.mu_w, prev_s_in, all_valid=all_valid, invalid_mask=invalid_mask)
        xa = self._shift(s_in, valid_mask, self.mu_a, prev_s_in, all_valid=all_valid, invalid_mask=invalid_mask)

        r_pre = self.proj_r(xr).view(B, L, H, dh)
        k_pre = self.proj_k(xk).view(B, L, H, dh)
        v_raw = self.proj_v(xv).view(B, L, H, dh)
        if self.v_res_down is not None and v_first is not None:
            assert self.v_res_base is not None and self.v_res_up is not None
            g_v = torch.sigmoid(
                self.v_res_base[None, None, :] + self.v_res_up(torch.tanh(self.v_res_down(s_in)))
            ).view(B, L, H, dh)
            v_pre = v_raw + g_v * (v_first - v_raw)
        else:
            g_v = None
            v_pre = v_raw

        w = torch.sigmoid(self.w_base[None, None, :] + self.w_up(torch.tanh(self.w_down(xw)))).view(B, L, H, dh)
        a = self.a_max * torch.sigmoid(self.a_base[None, None, :] + self.a_up(torch.tanh(self.a_down(xa))))
        out = {"r": r_pre, "k": k_pre, "v": v_pre, "v_raw": v_raw, "w": w, "a": a}
        if g_v is not None:
            out["g_v"] = g_v
        if self.g_down is not None:
            assert self.g_base is not None and self.g_up is not None
            out["g_out"] = torch.sigmoid(
                self.g_base[None, None, :] + self.g_up(torch.tanh(self.g_down(s_in)))
            )
        if self.proj_kap is not None:
            xkap = self._shift(s_in, valid_mask, self.mu_kap, prev_s_in, all_valid=all_valid, invalid_mask=invalid_mask)
            out["kap"] = self.proj_kap(xkap).view(B, L, H, dh)
        return out

    def forward_with_cache(
        self,
        s_in: Tensor,
        valid_mask: Tensor,
        *,
        diagnostics: bool = False,
        v_first: Tensor | None = None,
        state: dict[str, Tensor | None] | None = None,
        all_valid: bool | None = None,
        has_reset: bool | None = None,
        invalid_mask: Tensor | None = None,
        inv_valid_tokens: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict | None, dict[str, Tensor | None], Tensor]:
        prev_s_in = state.get("prev_s_in") if state is not None else None
        init_wkv = state.get("wkv") if state is not None else None
        av = bool(all_valid) if all_valid is not None else False
        inv3 = None if av else (invalid_mask if invalid_mask is not None else ~valid_mask[:, :, None])
        inv4 = None if av else inv3.unsqueeze(-1)  # type: ignore[union-attr]

        pre = self.project_pre(
            s_in,
            valid_mask,
            v_first=v_first,
            prev_s_in=prev_s_in,
            all_valid=av,
            invalid_mask=inv3,
        )
        r, r_ev, st_r = self.r_quant(pre["r"], valid_mask, diagnostics=diagnostics, all_valid=av, invalid_mask=inv4)
        k, k_ev, st_k = self.k_quant(pre["k"], valid_mask, diagnostics=diagnostics, all_valid=av, invalid_mask=inv4)
        v, v_ev, st_v = self.v_quant(pre["v"], valid_mask, diagnostics=diagnostics, all_valid=av, invalid_mask=inv4)
        if self.kap_quant is not None:
            kap, kap_ev, st_kap = self.kap_quant(
                pre["kap"], valid_mask, diagnostics=diagnostics, all_valid=av, invalid_mask=inv4
            )
        else:
            kap, kap_ev, st_kap = k, None, None

        y_heads, wkv_stats, final_wkv = wkv7_recurrence(
            r,
            k,
            v,
            kap,
            pre["w"],
            pre["a"],
            self.bonus,
            valid_mask,
            use_delta=self.use_delta,
            is_spike=self.is_spike,
            write_scale="iclr",
            return_state_stats=diagnostics,
            init_state=init_wkv,
            return_final_state=True,
            all_valid=all_valid,
            has_reset=has_reset,
        )
        y_norm = rmsnorm_last(y_heads, None if av else valid_mask).flatten(2) * self.out_gain[None, None, :]
        if "g_out" in pre:
            y_norm = y_norm * pre["g_out"]
        s_out, o_ev, st_o = self.o_quant(y_norm, valid_mask, diagnostics=diagnostics, all_valid=av, invalid_mask=inv3)
        mixed = self.out_proj(s_out)
        if not av:
            assert inv3 is not None
            mixed = mixed.masked_fill(inv3, 0.0)

        rl = s_in.new_zeros(())
        for quant, ev in ((self.r_quant, r_ev), (self.k_quant, k_ev), (self.v_quant, v_ev),
                          (self.kap_quant, kap_ev), (self.o_quant, o_ev)):
            if ev is not None:
                assert quant is not None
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
            if wkv_stats is not None:
                if "g_v" in pre:
                    gv_v = pre["g_v"][valid_mask[:, :, None, None].expand_as(pre["g_v"])]
                    wkv_stats["g_v_mean"] = float(gv_v.mean().item()) if gv_v.numel() else 0.0
                if "g_out" in pre:
                    go_v = pre["g_out"][valid_mask[:, :, None].expand_as(pre["g_out"])]
                    wkv_stats["g_out_mean"] = float(go_v.mean().item()) if go_v.numel() else 0.0
            stats = {"wkv": wkv_stats, "sites": {}}
            for nm, st in (("r", st_r), ("k", st_k), ("v", st_v), ("kap", st_kap), ("o", st_o)):
                if st is not None:
                    stats["sites"][nm] = st
        new_state: dict[str, Tensor | None] = {
            "wkv": final_wkv,
            "prev_s_in": last_valid_token(s_in, valid_mask, all_valid=av) if self.use_token_shift else None,
        }
        return mixed, rl, stats, new_state, pre["v_raw"]

    def forward(
        self,
        s_in: Tensor,
        valid_mask: Tensor,
        *,
        diagnostics: bool = False,
        v_first: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict | None]:
        mixed, rl, stats, _, _ = self.forward_with_cache(
            s_in,
            valid_mask,
            diagnostics=diagnostics,
            v_first=v_first,
            state=None,
        )
        return mixed, rl, stats
