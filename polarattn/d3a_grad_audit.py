"""PA2 D3-A: frozen training-batch per-group gradient, clipping, AdamW-step & displacement audit.

Strictly read-only on frozen PA2 training artifacts (pa2-v1-run) and official SST-2 train.tsv.
Never reads dev.tsv or test.tsv, never mutates checkpoints, and writes only to a separate
output directory (default: PolarAttention/results/pa2-v1-d3a).
"""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import random
import time

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from polarenc import runner

from . import paf_analysis, replay
from .formal_audit import _check_path, verify_seal
from .formal_protocol import FormalJob, fitting_data
from .formal_state import binding, cell_directory, require
from .pilot_protocol import data_binding, file_sha256

VERSION = 'pa2-d3a-grad-audit-v1'
ARMS_4 = ('signed-pow2_l1', 'magnitude-pow2_l1', 'signed-max_gap2', 'binary-pow2_l1')
CLIP_NORM = 1.0
LR = 3e-4
BETAS = (0.9, 0.999)
EPS = 1e-8
T95_DF9 = float(paf_analysis.T95)
GROUP_NAMES = (
    'token_embedding',
    'position_embedding',
    'embed_proj',
    'embed_rho',
    'attn_ln',
    'attn_q',
    'attn_k',
    'attn_v',
    'q_rho',
    'k_rho',
    'attn_out',
    'ffn',
    'deep_proj',
    'deep_rho',
    'head',
)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _paired_ci95(diffs: list[float]) -> dict:
    n = len(diffs)
    m = _mean(diffs)
    var = sum((x - m) ** 2 for x in diffs) / (n - 1) if n > 1 else 0.0
    sd = math.sqrt(var)
    half = T95_DF9 * sd / math.sqrt(n) if n == 10 else 0.0
    return {
        'mean': m,
        'sd': sd,
        'ci95': [m - half, m + half],
        'pos_seeds': sum(1 for x in diffs if x > 0),
        'neg_seeds': sum(1 for x in diffs if x < 0),
        'per_seed': diffs,
    }


def parameter_slices(model: nn.Module) -> dict[str, list[tuple[str, Tensor, slice | None]]]:
    """Partition 100% of trainable parameters into 15 disjoint semantic groups.

    ``block.attn.qkv.{weight,bias}`` is sliced along dim 0 into exact equal thirds
    corresponding to Q [0:d], K [d:2d], and V [2d:3d].
    """
    width = model.width
    groups: dict[str, list[tuple[str, Tensor, slice | None]]] = {g: [] for g in GROUP_NAMES}
    seen_elements = 0
    total_elements = sum(p.numel() for p in model.parameters() if p.requires_grad)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name == 'token_embedding.weight':
            groups['token_embedding'].append((name, param, None))
            seen_elements += param.numel()
        elif name == 'position_embedding.weight':
            groups['position_embedding'].append((name, param, None))
            seen_elements += param.numel()
        elif name in ('embed_projection.weight', 'embed_projection.bias'):
            groups['embed_proj'].append((name, param, None))
            seen_elements += param.numel()
        elif name == 'embed.rho':
            groups['embed_rho'].append((name, param, None))
            seen_elements += param.numel()
        elif name in ('block.attn_norm.weight', 'block.attn_norm.bias'):
            groups['attn_ln'].append((name, param, None))
            seen_elements += param.numel()
        elif name in ('block.attn.qkv.weight', 'block.attn.qkv.bias'):
            require(param.shape[0] == 3 * width, f'unexpected qkv shape for {name}: {tuple(param.shape)}')
            groups['attn_q'].append((name, param, slice(0, width)))
            groups['attn_k'].append((name, param, slice(width, 2 * width)))
            groups['attn_v'].append((name, param, slice(2 * width, 3 * width)))
            seen_elements += param.numel()
        elif name == 'block.attn.q_quantizer.rho':
            groups['q_rho'].append((name, param, None))
            seen_elements += param.numel()
        elif name == 'block.attn.k_quantizer.rho':
            groups['k_rho'].append((name, param, None))
            seen_elements += param.numel()
        elif name in ('block.attn.out.weight', 'block.attn.out.bias'):
            groups['attn_out'].append((name, param, None))
            seen_elements += param.numel()
        elif name.startswith(('block.ff_norm.', 'block.fc1.', 'block.fc2.')):
            groups['ffn'].append((name, param, None))
            seen_elements += param.numel()
        elif name in ('deep_projection.weight', 'deep_projection.bias'):
            groups['deep_proj'].append((name, param, None))
            seen_elements += param.numel()
        elif name == 'deep.rho':
            groups['deep_rho'].append((name, param, None))
            seen_elements += param.numel()
        elif name in ('head.weight', 'head.bias'):
            groups['head'].append((name, param, None))
            seen_elements += param.numel()
        else:
            raise ValueError(f'unassigned trainable parameter: {name}')

    require(seen_elements == total_elements,
            f'parameter partition mismatch: assigned {seen_elements} != total {total_elements}')
    return groups


def _slice_tensor(t: Tensor, sl: slice | None) -> Tensor:
    return t if sl is None else t[sl]


def _extract_group_grads(groups: dict[str, list[tuple[str, Tensor, slice | None]]]) -> dict[str, list[Tensor]]:
    out: dict[str, list[Tensor]] = {}
    for g, items in groups.items():
        tensors = []
        for _, p, sl in items:
            if p.grad is None:
                tensors.append(torch.zeros_like(_slice_tensor(p.detach(), sl)))
            else:
                tensors.append(_slice_tensor(p.grad.detach(), sl).clone())
        out[g] = tensors
    return out


def _group_sq_norm(tensors: list[Tensor]) -> float:
    return sum(t.double().square().sum().item() for t in tensors)


def _group_dot(a: list[Tensor], b: list[Tensor]) -> float:
    return sum((x.double() * y.double()).sum().item() for x, y in zip(a, b, strict=True))


def _group_nonzero_frac(tensors: list[Tensor]) -> float:
    nz = sum(int((t != 0).sum().item()) for t in tensors)
    tot = sum(t.numel() for t in tensors)
    return nz / tot if tot > 0 else 0.0


def _token_active_row_coverage(token_grad: Tensor, ids: Tensor, mask: Tensor) -> float:
    present = torch.unique(ids[mask])
    if present.numel() == 0:
        return 0.0
    rows = token_grad[present]
    active = (rows.abs().amax(dim=-1) > 0).sum().item()
    return float(active) / float(present.numel())


def _simulate_adamw_update_norms(
    model: nn.Module,
    groups: dict[str, list[tuple[str, Tensor, slice | None]]],
    clipped_grads_by_param: dict[int, Tensor],
    opt_state: dict | None,
) -> dict[str, dict[str, float]]:
    """Compute exact 1-step AdamW parameter update L2 norms without mutating model or optimizer.

    Uses the exact PyTorch AdamW (decoupled weight decay, foreach=False, fused=False) formula:
      step <- step + 1
      m <- beta1 * m + (1 - beta1) * g
      v <- beta2 * v + (1 - beta2) * g^2
      theta_new = theta * (1 - lr * wd) - lr * (m / (1 - beta1^step)) / (sqrt(v / (1 - beta2^step)) + eps)
      delta = theta_new - theta
    """
    b1, b2 = BETAS
    opt_groups = model.optimizer_groups()
    ordered_params = [p for grp in opt_groups for p in grp['params']]
    decay_by_pid = {id(p): float(grp['weight_decay']) for grp in opt_groups for p in grp['params']}
    param_to_idx = {id(p): idx for idx, p in enumerate(ordered_params)}
    saved_state = opt_state.get('state', {}) if opt_state is not None else {}

    delta_by_param: dict[int, Tensor] = {}
    v_rms_by_param: dict[int, Tensor] = {}
    for p in ordered_params:
        if not p.requires_grad:
            continue
        pid = id(p)
        g = clipped_grads_by_param[pid]
        idx = param_to_idx[pid]
        st = saved_state.get(idx)
        if st is not None and 'exp_avg' in st:
            step = int(st['step'].item() if isinstance(st['step'], Tensor) else st['step']) + 1
            m_prev = st['exp_avg'].to(device=p.device, dtype=p.dtype)
            v_prev = st['exp_avg_sq'].to(device=p.device, dtype=p.dtype)
            require(m_prev.shape == p.shape and v_prev.shape == p.shape,
                    f'AdamW state shape mismatch at optimizer index {idx}: {tuple(m_prev.shape)} vs {tuple(p.shape)}')
        else:
            step = 1
            m_prev = torch.zeros_like(p)
            v_prev = torch.zeros_like(p)
        m_new = b1 * m_prev + (1.0 - b1) * g
        v_new = b2 * v_prev + (1.0 - b2) * (g * g)
        bc1 = 1.0 - (b1 ** step)
        bc2 = 1.0 - (b2 ** step)
        wd = decay_by_pid[pid]
        step_size = LR / bc1
        denom = (v_new.sqrt() / math.sqrt(bc2)) + EPS
        # Exact decoupled weight decay + adaptive step matching torch.optim.AdamW
        delta = (-LR * wd) * p.detach() - step_size * (m_new / denom)
        delta_by_param[pid] = delta
        v_rms_by_param[pid] = v_new / bc2

    out: dict[str, dict[str, float]] = {}
    for g_name, items in groups.items():
        d_sq = 0.0
        p_sq = 0.0
        v_sum = 0.0
        v_cnt = 0
        for _, p, sl in items:
            pid = id(p)
            ds = _slice_tensor(delta_by_param[pid], sl).double()
            ps = _slice_tensor(p.detach(), sl).double()
            vs = _slice_tensor(v_rms_by_param[pid], sl).double()
            d_sq += ds.square().sum().item()
            p_sq += ps.square().sum().item()
            v_sum += vs.sum().item()
            v_cnt += vs.numel()
        d_norm = math.sqrt(d_sq)
        p_norm = math.sqrt(p_sq)
        out[g_name] = {
            'update_l2': d_norm,
            'rel_update': d_norm / max(p_norm, 1e-12),
            'adam_v_rms': math.sqrt(v_sum / v_cnt) if v_cnt > 0 else 0.0,
        }
    return out


def _branch_ce_gradients(model: nn.Module, ids: Tensor, mask: Tensor, labels: Tensor) -> dict[str, dict[str, float]]:
    """Measure CE gradient on U_Q and U_K split into positive vs negative surrogate windows."""
    captured: dict[str, Tensor] = {}
    attn = model.block.attn

    def hook_quantizer(tag: str):
        def _hook(_mod, inputs, _output):
            u = inputs[0]
            u.retain_grad()
            captured[tag] = u
        return _hook

    handles = []
    if attn.q_quantizer is not None:
        handles.append(attn.q_quantizer.register_forward_hook(hook_quantizer('q')))
    if attn.k_quantizer is not None:
        handles.append(attn.k_quantizer.register_forward_hook(hook_quantizer('k')))

    model.zero_grad(set_to_none=True)
    try:
        logits, _, stats = model(ids, mask, details=True)
        ce = F.cross_entropy(logits, labels)
        ce.backward()
    finally:
        for h in handles:
            h.remove()

    # Align mask with padded width inside model._features
    _, pad_mask = model._pad_to_width(ids, mask)
    valid_5d = pad_mask[None, :, None, :, None]  # [1,B,1,L,1]

    result: dict[str, dict[str, float]] = {}
    for tag, quantizer, qstats in (
        ('q', attn.q_quantizer, stats['attention']['q_stats']),
        ('k', attn.k_quantizer, stats['attention']['k_stats']),
    ):
        if quantizer is None or tag not in captured or captured[tag].grad is None:
            continue
        u = captured[tag].detach()
        g = captured[tag].grad.detach()
        theta = quantizer.theta.detach()[:, None, :, None, None]  # [T,1,H,1,1]
        win = quantizer.window.detach()[:, None, :, None, None]
        pos_win = ((u - theta).abs() < win) & valid_5d
        neg_win = ((u + theta).abs() < win) & valid_5d
        denom = float(pad_mask.sum().item() * u.shape[0] * u.shape[2] * u.shape[-1])
        pos_g = g[pos_win].double()
        neg_g = g[neg_win].double()
        result[tag] = {
            'pos_win_rate': float(pos_win.sum().item()) / denom,
            'neg_win_rate': float(neg_win.sum().item()) / denom,
            'pos_ce_grad_l2': math.sqrt(pos_g.square().sum().item()) if pos_g.numel() else 0.0,
            'neg_ce_grad_l2': math.sqrt(neg_g.square().sum().item()) if neg_g.numel() else 0.0,
            'pos_ce_grad_nz_frac': float((pos_g != 0).sum().item()) / max(1, pos_g.numel()),
            'neg_ce_grad_nz_frac': float((neg_g != 0).sum().item()) / max(1, neg_g.numel()),
            'event_rate': float(qstats['event'].sum().item()) / float(qstats['denominator'].sum().item()),
            'pos_rate': float(qstats['pos'].sum().item()) / float(qstats['denominator'].sum().item()),
            'neg_rate': float(qstats['neg'].sum().item()) / float(qstats['denominator'].sum().item()),
        }

    # Also capture embed & deep window rates from details
    for site in ('embed', 'deep'):
        st = stats[site]
        denom = float(st['denominator'].sum().item())
        result[site] = {
            'event_rate': float(st['event'].sum().item()) / denom,
            'near_pos_rate': float(st['near_pos'].sum().item()) / denom,
            'near_neg_rate': float(st['near_neg'].sum().item()) / denom,
        }
    model.zero_grad(set_to_none=True)
    return result


def audit_snapshot(
    model: nn.Module,
    batches: list[tuple[Tensor, Tensor, Tensor]],
    *,
    regularizer: float = 0.50,
    clip_norm: float = CLIP_NORM,
    opt_state: dict | None = None,
) -> dict:
    """Run exact frozen-batch CE / rate / total gradient & AdamW audit without mutating model."""
    model.train()
    groups = parameter_slices(model)
    n_batches = len(batches)
    require(n_batches > 0, 'audit_snapshot requires at least one batch')

    # Accumulators
    global_acc = {
        'ce_loss': 0.0,
        'rate_loss': 0.0,
        'total_loss': 0.0,
        'preclip_tot_l2': 0.0,
        'preclip_ce_l2': 0.0,
        'preclip_fr_l2': 0.0,
        'clip_factor': 0.0,
        'clipped_batches': 0,
        'max_linearity_rel_err': 0.0,
        'max_partition_rel_err': 0.0,
        'global_cos_sum': 0.0,
        'global_cos_valid': 0,
    }
    group_acc = {
        g: {
            'ce_l2': 0.0,
            'fr_l2': 0.0,
            'tot_l2': 0.0,
            'sq_share': 0.0,
            'ce_sq_share': 0.0,
            'postclip_tot_l2': 0.0,
            'postclip_ce_l2': 0.0,
            'ce_nz_frac': 0.0,
            'fr_nz_frac': 0.0,
            'tot_nz_frac': 0.0,
            'cos_ce_fr_sum': 0.0,
            'cos_ce_fr_valid': 0,
            'ce_zero_batches': 0,
            'fr_zero_batches': 0,
            'adamw_update_l2': 0.0,
            'adamw_rel_update': 0.0,
            'adam_v_rms': 0.0,
        }
        for g in GROUP_NAMES
    }
    token_active_cov = {'ce': 0.0, 'fr': 0.0, 'tot': 0.0}
    branch_acc: dict[str, dict[str, float]] = {}

    for x, valid, y in batches:
        # 1) CE alone
        model.zero_grad(set_to_none=True)
        logits, _ = model(x, valid)
        ce = F.cross_entropy(logits, y)
        require(bool(torch.isfinite(ce)), 'nonfinite CE loss')
        ce.backward()
        g_ce = _extract_group_grads(groups)
        token_active_cov['ce'] += _token_active_row_coverage(g_ce['token_embedding'][0], x, valid)

        # 2) lambda * rate_loss alone
        model.zero_grad(set_to_none=True)
        _, rate_loss = model(x, valid)
        fr_obj = regularizer * rate_loss
        require(bool(torch.isfinite(fr_obj)), 'nonfinite rate loss')
        fr_obj.backward()
        g_fr = _extract_group_grads(groups)
        token_active_cov['fr'] += _token_active_row_coverage(g_fr['token_embedding'][0], x, valid)

        # 3) Total objective = CE + lambda * rate_loss
        model.zero_grad(set_to_none=True)
        logits, rate_loss = model(x, valid)
        ce = F.cross_entropy(logits, y)
        total = ce + regularizer * rate_loss
        require(bool(torch.isfinite(total)), 'nonfinite total loss')
        total.backward()
        g_tot = _extract_group_grads(groups)
        token_active_cov['tot'] += _token_active_row_coverage(g_tot['token_embedding'][0], x, valid)

        # Exact total norm via PyTorch's reference vector norm
        raw_param_grads = {id(p): (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
                           for p in model.parameters() if p.requires_grad}
        tot_sq_ref = sum(t.double().square().sum().item() for t in raw_param_grads.values())
        tot_sq_parts = sum(_group_sq_norm(g_tot[g]) for g in GROUP_NAMES)
        ce_sq_tot = sum(_group_sq_norm(g_ce[g]) for g in GROUP_NAMES)
        fr_sq_tot = sum(_group_sq_norm(g_fr[g]) for g in GROUP_NAMES)
        part_rel = abs(tot_sq_parts - tot_sq_ref) / max(1.0, tot_sq_ref)
        require(part_rel <= 1e-5, f'parameter group partition squared-norm mismatch: {part_rel:.3e}')
        global_acc['max_partition_rel_err'] = max(global_acc['max_partition_rel_err'], part_rel)

        # Linearity invariant: g_tot == g_ce + g_fr
        lin_err_sq = 0.0
        for g in GROUP_NAMES:
            for a, b, c in zip(g_tot[g], g_ce[g], g_fr[g], strict=True):
                lin_err_sq += (a.double() - (b.double() + c.double())).square().sum().item()
        lin_rel = math.sqrt(lin_err_sq) / max(1.0, math.sqrt(tot_sq_ref))
        require(lin_rel <= 1e-5, f'CE + fr gradient linearity check failed: rel_err={lin_rel:.3e}')
        global_acc['max_linearity_rel_err'] = max(global_acc['max_linearity_rel_err'], lin_rel)

        tot_l2 = math.sqrt(tot_sq_ref)
        ce_l2 = math.sqrt(ce_sq_tot)
        fr_l2 = math.sqrt(fr_sq_tot)
        kappa = min(1.0, clip_norm / tot_l2) if tot_l2 > 0.0 else 1.0

        global_acc['ce_loss'] += float(ce.detach().item())
        global_acc['rate_loss'] += float(rate_loss.detach().item())
        global_acc['total_loss'] += float(total.detach().item())
        global_acc['preclip_tot_l2'] += tot_l2
        global_acc['preclip_ce_l2'] += ce_l2
        global_acc['preclip_fr_l2'] += fr_l2
        global_acc['clip_factor'] += kappa
        global_acc['clipped_batches'] += int(tot_l2 > clip_norm)

        if ce_l2 > 0.0 and fr_l2 > 0.0:
            dot_all = sum(_group_dot(g_ce[g], g_fr[g]) for g in GROUP_NAMES)
            global_acc['global_cos_sum'] += dot_all / (ce_l2 * fr_l2)
            global_acc['global_cos_valid'] += 1

        # Exact clipped gradients for simulated 1-step AdamW
        clipped_by_param = {pid: grad * kappa for pid, grad in raw_param_grads.items()}
        adamw_step = _simulate_adamw_update_norms(model, groups, clipped_by_param, opt_state)

        for g in GROUP_NAMES:
            ga = group_acc[g]
            sq_c = _group_sq_norm(g_ce[g])
            sq_f = _group_sq_norm(g_fr[g])
            sq_t = _group_sq_norm(g_tot[g])
            lc, lf, lt = math.sqrt(sq_c), math.sqrt(sq_f), math.sqrt(sq_t)
            ga['ce_l2'] += lc
            ga['fr_l2'] += lf
            ga['tot_l2'] += lt
            ga['sq_share'] += (sq_t / tot_sq_ref) if tot_sq_ref > 0.0 else 0.0
            ga['ce_sq_share'] += (sq_c / ce_sq_tot) if ce_sq_tot > 0.0 else 0.0
            ga['postclip_tot_l2'] += kappa * lt
            ga['postclip_ce_l2'] += kappa * lc
            ga['ce_nz_frac'] += _group_nonzero_frac(g_ce[g])
            ga['fr_nz_frac'] += _group_nonzero_frac(g_fr[g])
            ga['tot_nz_frac'] += _group_nonzero_frac(g_tot[g])
            if lc == 0.0:
                ga['ce_zero_batches'] += 1
            if lf == 0.0:
                ga['fr_zero_batches'] += 1
            if lc > 0.0 and lf > 0.0:
                ga['cos_ce_fr_sum'] += _group_dot(g_ce[g], g_fr[g]) / (lc * lf)
                ga['cos_ce_fr_valid'] += 1
            ga['adamw_update_l2'] += adamw_step[g]['update_l2']
            ga['adamw_rel_update'] += adamw_step[g]['rel_update']
            ga['adam_v_rms'] += adamw_step[g]['adam_v_rms']

        # 4) Branch-level CE gradients & surrogate window coverage
        br = _branch_ce_gradients(model, x, valid, y)
        for site, metrics in br.items():
            if site not in branch_acc:
                branch_acc[site] = {k: 0.0 for k in metrics}
            for k, v in metrics.items():
                branch_acc[site][k] += v

    model.zero_grad(set_to_none=True)

    global_out = {
        'n_batches': n_batches,
        'ce_loss': global_acc['ce_loss'] / n_batches,
        'rate_loss': global_acc['rate_loss'] / n_batches,
        'total_loss': global_acc['total_loss'] / n_batches,
        'preclip_tot_l2': global_acc['preclip_tot_l2'] / n_batches,
        'preclip_ce_l2': global_acc['preclip_ce_l2'] / n_batches,
        'preclip_fr_l2': global_acc['preclip_fr_l2'] / n_batches,
        'clip_factor': global_acc['clip_factor'] / n_batches,
        'clipped_rate': global_acc['clipped_batches'] / n_batches,
        'global_cos_ce_fr': (global_acc['global_cos_sum'] / global_acc['global_cos_valid']
                             if global_acc['global_cos_valid'] > 0 else None),
        'global_cos_valid_batches': global_acc['global_cos_valid'],
        'max_linearity_rel_err': global_acc['max_linearity_rel_err'],
        'max_partition_rel_err': global_acc['max_partition_rel_err'],
        'token_active_row_cov': {k: v / n_batches for k, v in token_active_cov.items()},
    }
    groups_out = {}
    for g in GROUP_NAMES:
        ga = group_acc[g]
        groups_out[g] = {
            'ce_l2': ga['ce_l2'] / n_batches,
            'fr_l2': ga['fr_l2'] / n_batches,
            'tot_l2': ga['tot_l2'] / n_batches,
            'sq_share': ga['sq_share'] / n_batches,
            'ce_sq_share': ga['ce_sq_share'] / n_batches,
            'postclip_tot_l2': ga['postclip_tot_l2'] / n_batches,
            'postclip_ce_l2': ga['postclip_ce_l2'] / n_batches,
            'ce_nz_frac': ga['ce_nz_frac'] / n_batches,
            'fr_nz_frac': ga['fr_nz_frac'] / n_batches,
            'tot_nz_frac': ga['tot_nz_frac'] / n_batches,
            'cos_ce_fr': (ga['cos_ce_fr_sum'] / ga['cos_ce_fr_valid'] if ga['cos_ce_fr_valid'] > 0 else None),
            'cos_ce_fr_valid_batches': ga['cos_ce_fr_valid'],
            'ce_zero_batches': ga['ce_zero_batches'],
            'fr_zero_batches': ga['fr_zero_batches'],
            'adamw_update_l2': ga['adamw_update_l2'] / n_batches,
            'adamw_rel_update': ga['adamw_rel_update'] / n_batches,
            'adam_v_rms': ga['adam_v_rms'] / n_batches,
        }
    branches_out = {site: {k: v / n_batches for k, v in m.items()} for site, m in branch_acc.items()}
    return {'global': global_out, 'groups': groups_out, 'branches': branches_out}


def parameter_displacement(model_init: nn.Module, state_target: dict[str, Tensor]) -> dict[str, dict[str, float]]:
    """Compute exact per-group L2 displacement ||theta_target - theta_init||_2."""
    groups = parameter_slices(model_init)
    out: dict[str, dict[str, float]] = {}
    for g, items in groups.items():
        diff_sq = 0.0
        init_sq = 0.0
        tgt_sq = 0.0
        for name, p_init, sl in items:
            a = _slice_tensor(p_init.detach().cpu(), sl).double()
            b = _slice_tensor(state_target[name].detach().cpu(), sl).double()
            diff_sq += (b - a).square().sum().item()
            init_sq += a.square().sum().item()
            tgt_sq += b.square().sum().item()
        d_l2 = math.sqrt(diff_sq)
        i_l2 = math.sqrt(init_sq)
        out[g] = {
            'disp_l2': d_l2,
            'init_l2': i_l2,
            'target_l2': math.sqrt(tgt_sq),
            'rel_disp': d_l2 / max(i_l2, 1e-12),
        }
    return out


def _reconstruct_init_model(job: FormalJob, data, device: torch.device, expected_calibration: dict) -> nn.Module:
    torch.manual_seed(job.seed)
    random.seed(job.seed)
    model = job.model(data.vocab_size).to(device)
    cal = runner._plain(model.calibrate(data.calibration.tokens, data.calibration.mask, job.batch_size))
    # Verify exact calibration parity against sealed resume.pt['calibration']
    for site in ('embed', 'deep'):
        for key in ('pos', 'neg', 'event', 'theta', 'window'):
            a = torch.tensor(cal[site][key], dtype=torch.float64)
            b = torch.tensor(expected_calibration[site][key], dtype=torch.float64)
            require(torch.allclose(a, b, atol=1e-6, rtol=1e-5),
                    f'Step-0 init calibration mismatch at {site}.{key} for seed={job.seed} {job.qk_mode}x{job.mapping}')
    for qk in ('q', 'k'):
        for key in ('pos', 'neg', 'event', 'theta', 'window'):
            a = torch.tensor(cal['attention'][qk][key], dtype=torch.float64)
            b = torch.tensor(expected_calibration['attention'][qk][key], dtype=torch.float64)
            require(torch.allclose(a, b, atol=1e-6, rtol=1e-5),
                    f'Step-0 init calibration mismatch at attn.{qk}.{key} for seed={job.seed} {job.qk_mode}x{job.mapping}')
    return model


def _load_pa2_sources(training: Path) -> tuple[dict, dict[tuple[int, str], tuple[dict, dict]]]:
    for name in ('plan.json', 'status.json', 'training_seal.json'):
        _check_path(training / name)
    train = runner.read_json(training / 'plan.json')
    seal = verify_seal(training, train)
    status = runner.read_json(training / 'status.json')
    require(status['status'] == 'sealed' and status['n_completed_cells'] == 90
            and status['plan_id'] == replay._TRAIN_PLAN and status['seal_id'] == seal['seal_id'] == replay._SEAL,
            'PA2 training seal verification failed')
    by_key: dict[tuple[int, str], tuple[dict, dict]] = {}
    for cell, cert in zip(train['cells'], seal['certificates'], strict=True):
        if cell['arm'] not in ARMS_4:
            continue
        receipt = cell_directory(training, cell) / 'certificate.json'
        _check_path(receipt)
        require(binding(receipt) == cert, f'bad certificate: {receipt}')
        by_key[(cell['seed'], cell['arm'])] = (cell, cert)
    require(len(by_key) == 40, f'expected 40 sources across 4 arms, got {len(by_key)}')
    return train, by_key


def _make_epoch_batches(data, seed: int, epoch: int, n_batches: int, batch_size: int, device: torch.device):
    n_train = len(data.train.labels)
    perm = runner.order_for_epoch(n_train, seed, epoch)
    batches = []
    for i in range(n_batches):
        idx = perm[i * batch_size:(i + 1) * batch_size]
        batches.append((
            data.train.tokens[idx].to(device),
            data.train.mask[idx].to(device),
            data.train.labels[idx].to(device),
        ))
    return batches


def _run_seed(seed: int, train_plan: dict, sources: dict, data, training_dir: Path, device: torch.device,
              n_batches: int) -> dict:
    t0 = time.monotonic()
    batch_size = train_plan['recipe']['batch_size']
    init_batches = _make_epoch_batches(data, seed, 0, n_batches, batch_size, device)
    final_batches = _make_epoch_batches(data, seed, 5, n_batches, batch_size, device)

    arms_out = {}
    for arm in ARMS_4:
        cell, cert = sources[(seed, arm)]
        job, best_state = replay._checkpoint(training_dir, train_plan, cell, cert)
        record = torch.load(cell_directory(training_dir, cell) / 'resume.pt', map_location='cpu', weights_only=True)

        # 1) Step-0 calibrated init audit
        model_init = _reconstruct_init_model(job, data, device, record['calibration'])
        init_audit = audit_snapshot(model_init, init_batches, regularizer=job.regularizer, opt_state=None)

        # 2) Cumulative parameter displacement: init -> best and init -> final
        disp_best = parameter_displacement(model_init, best_state)
        disp_final = parameter_displacement(model_init, record['model'])

        # 3) Final (epoch 6) checkpoint + exact saved AdamW optimizer audit (in-memory only)
        model_final = job.model(data.vocab_size).to(device)
        model_final.load_state_dict(record['model'], strict=True)
        final_audit = audit_snapshot(model_final, final_batches, regularizer=job.regularizer,
                                     opt_state=record['optimizer'])

        arms_out[arm] = {
            'best_epoch': cert['best_epoch'],
            'final_epoch': record['epoch'],
            'completed_steps': record['completed_steps'],
            'init_audit': init_audit,
            'final_audit': final_audit,
            'disp_init_to_best': disp_best,
            'disp_init_to_final': disp_final,
        }
        del model_init, model_final, record
        torch.cuda.empty_cache()

    return {
        'version': VERSION,
        'seed': seed,
        'n_batches_per_snapshot': n_batches,
        'elapsed_seconds': time.monotonic() - t0,
        'arms': arms_out,
    }


def _summarize(units: list[dict]) -> dict:
    assert [u['seed'] for u in units] == list(range(10))
    arms_summary = {}
    for arm in ARMS_4:
        items = [u['arms'][arm] for u in units]
        arm_out = {}
        for snap in ('init_audit', 'final_audit'):
            g_keys = ('ce_loss', 'rate_loss', 'total_loss', 'preclip_tot_l2', 'preclip_ce_l2',
                      'preclip_fr_l2', 'clip_factor', 'clipped_rate')
            gl = {k: _mean([it[snap]['global'][k] for it in items]) for k in g_keys}
            cos_vals = [it[snap]['global']['global_cos_ce_fr'] for it in items if it[snap]['global']['global_cos_ce_fr'] is not None]
            gl['global_cos_ce_fr'] = _mean(cos_vals) if cos_vals else None
            gl['token_active_row_cov'] = {
                k: _mean([it[snap]['global']['token_active_row_cov'][k] for it in items])
                for k in ('ce', 'fr', 'tot')
            }
            gl['max_linearity_rel_err'] = max(it[snap]['global']['max_linearity_rel_err'] for it in items)
            gl['max_partition_rel_err'] = max(it[snap]['global']['max_partition_rel_err'] for it in items)

            gr = {}
            for g in GROUP_NAMES:
                g_metrics = ('ce_l2', 'fr_l2', 'tot_l2', 'sq_share', 'ce_sq_share', 'postclip_tot_l2',
                             'postclip_ce_l2', 'ce_nz_frac', 'fr_nz_frac', 'tot_nz_frac',
                             'adamw_update_l2', 'adamw_rel_update', 'adam_v_rms')
                entry = {k: _mean([it[snap]['groups'][g][k] for it in items]) for k in g_metrics}
                cvals = [it[snap]['groups'][g]['cos_ce_fr'] for it in items if it[snap]['groups'][g]['cos_ce_fr'] is not None]
                entry['cos_ce_fr'] = _mean(cvals) if cvals else None
                entry['cos_valid_seeds'] = len(cvals)
                entry['ce_zero_batches_total'] = sum(it[snap]['groups'][g]['ce_zero_batches'] for it in items)
                entry['fr_zero_batches_total'] = sum(it[snap]['groups'][g]['fr_zero_batches'] for it in items)
                gr[g] = entry

            br = {}
            for site in items[0][snap]['branches']:
                br[site] = {k: _mean([it[snap]['branches'][site][k] for it in items])
                            for k in items[0][snap]['branches'][site]}

            arm_out[snap] = {'global': gl, 'groups': gr, 'branches': br}

        for dkey in ('disp_init_to_best', 'disp_init_to_final'):
            arm_out[dkey] = {
                g: {k: _mean([it[dkey][g][k] for it in items]) for k in ('disp_l2', 'init_l2', 'target_l2', 'rel_disp')}
                for g in GROUP_NAMES
            }
        arms_summary[arm] = arm_out

    # Paired contrasts across the 3 primary comparisons
    contrasts = {}
    for left, right in (
        ('signed-pow2_l1', 'magnitude-pow2_l1'),
        ('signed-pow2_l1', 'signed-max_gap2'),
        ('signed-pow2_l1', 'binary-pow2_l1'),
    ):
        ckey = f'{left}__minus__{right}'
        cval = {}
        for snap in ('init_audit', 'final_audit'):
            cval[snap] = {
                'preclip_tot_l2': _paired_ci95([
                    u['arms'][left][snap]['global']['preclip_tot_l2']
                    - u['arms'][right][snap]['global']['preclip_tot_l2'] for u in units
                ]),
                'clip_factor': _paired_ci95([
                    u['arms'][left][snap]['global']['clip_factor']
                    - u['arms'][right][snap]['global']['clip_factor'] for u in units
                ]),
                'token_emb_postclip_ce_l2': _paired_ci95([
                    u['arms'][left][snap]['groups']['token_embedding']['postclip_ce_l2']
                    - u['arms'][right][snap]['groups']['token_embedding']['postclip_ce_l2'] for u in units
                ]),
                'token_emb_adamw_update_l2': _paired_ci95([
                    u['arms'][left][snap]['groups']['token_embedding']['adamw_update_l2']
                    - u['arms'][right][snap]['groups']['token_embedding']['adamw_update_l2'] for u in units
                ]),
                'embed_proj_postclip_ce_l2': _paired_ci95([
                    u['arms'][left][snap]['groups']['embed_proj']['postclip_ce_l2']
                    - u['arms'][right][snap]['groups']['embed_proj']['postclip_ce_l2'] for u in units
                ]),
                'embed_proj_adamw_update_l2': _paired_ci95([
                    u['arms'][left][snap]['groups']['embed_proj']['adamw_update_l2']
                    - u['arms'][right][snap]['groups']['embed_proj']['adamw_update_l2'] for u in units
                ]),
                'attn_qk_sq_share': _paired_ci95([
                    (u['arms'][left][snap]['groups']['attn_q']['sq_share']
                     + u['arms'][left][snap]['groups']['attn_k']['sq_share'])
                    - (u['arms'][right][snap]['groups']['attn_q']['sq_share']
                       + u['arms'][right][snap]['groups']['attn_k']['sq_share'])
                    for u in units
                ]),
            }
        cval['disp_init_to_final'] = {
            g: _paired_ci95([
                u['arms'][left]['disp_init_to_final'][g]['disp_l2']
                - u['arms'][right]['disp_init_to_final'][g]['disp_l2'] for u in units
            ])
            for g in ('token_embedding', 'embed_proj', 'attn_q', 'attn_k', 'attn_v', 'attn_out', 'ffn', 'deep_proj')
        }
        contrasts[ckey] = cval

    return {
        'version': VERSION,
        'n_seeds': 10,
        'n_batches_per_snapshot': units[0]['n_batches_per_snapshot'],
        'total_elapsed_seconds': sum(u['elapsed_seconds'] for u in units),
        'arms': arms_summary,
        'contrasts': contrasts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='PA2 D3-A frozen training-batch gradient & displacement audit.')
    parser.add_argument('--train-tsv', type=Path, default=Path('PolarEncoder/data/SST-2/train.tsv'))
    parser.add_argument('--training', type=Path, default=Path('PolarAttention/results/pa2-v1-run'))
    parser.add_argument('--output', type=Path, default=Path('PolarAttention/results/pa2-v1-d3a'))
    parser.add_argument('--batches', type=int, default=32, help='Frozen training batches per snapshot (default: 32)')
    args = parser.parse_args()
    require(args.batches >= 1, '--batches must be >= 1')

    out_dir = args.output.resolve()
    require(not out_dir.is_relative_to(args.training.resolve()),
            'D3-A output directory must be separate from frozen PA2 training directory')
    (out_dir / 'units').mkdir(parents=True, exist_ok=True)

    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    device = torch.device('cuda:0')
    require(torch.cuda.is_available(), 'CUDA is required to match frozen PA2 runtime')

    train_plan, sources = _load_pa2_sources(args.training)
    data = fitting_data(args.train_tsv)
    modeled = data_binding(data)
    modeled.pop('formal_train_rows_for_cost_only')
    require({**modeled, 'role': 'formal'} == train_plan['fit'],
            'train.tsv binding does not match sealed PA2 plan')

    units = []
    for seed in range(10):
        unit_path = out_dir / 'units' / f'seed-{seed}.json'
        if unit_path.exists():
            unit = runner.read_json(unit_path)
            require(unit.get('n_batches_per_snapshot') == args.batches,
                    f'existing unit batch count mismatch: {unit_path}')
            print(f'[seed {seed}] loaded existing unit ({unit["elapsed_seconds"]:.1f}s)', flush=True)
        else:
            unit = _run_seed(seed, train_plan, sources, data, args.training, device, args.batches)
            runner.atomic_json(unit_path, unit)
            sp = unit['arms']['signed-pow2_l1']
            mp = unit['arms']['magnitude-pow2_l1']
            sx = unit['arms']['signed-max_gap2']
            print(
                f'[seed {seed}] done in {unit["elapsed_seconds"]:.1f}s | '
                f'INIT gTot(S*P/M*P/S*X)={sp["init_audit"]["global"]["preclip_tot_l2"]:.2f}/'
                f'{mp["init_audit"]["global"]["preclip_tot_l2"]:.2f}/'
                f'{sx["init_audit"]["global"]["preclip_tot_l2"]:.2f} '
                f'kappa={sp["init_audit"]["global"]["clip_factor"]:.3f}/'
                f'{mp["init_audit"]["global"]["clip_factor"]:.3f}/'
                f'{sx["init_audit"]["global"]["clip_factor"]:.3f} | '
                f'DISP tokEmb={sp["disp_init_to_final"]["token_embedding"]["disp_l2"]:.2f}/'
                f'{mp["disp_init_to_final"]["token_embedding"]["disp_l2"]:.2f}/'
                f'{sx["disp_init_to_final"]["token_embedding"]["disp_l2"]:.2f}',
                flush=True,
            )
        units.append(unit)

    summary = _summarize(units)
    summary['unit_sha256'] = [file_sha256(out_dir / 'units' / f'seed-{s}.json') for s in range(10)]
    summary_path = out_dir / 'summary.json'
    runner.atomic_json(summary_path, summary)
    print(f'Summary written to {summary_path} (sha256={file_sha256(summary_path)})', flush=True)


if __name__ == '__main__':
    main()
