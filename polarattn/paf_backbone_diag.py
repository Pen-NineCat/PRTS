"""Post-hoc internal diagnostic: PA-F supplementary audit and backbone-leakage analysis.

Strictly read-only on frozen PA2 training (pa2-v1-run) and PA-F (pa-f-v1) artifacts,
using only the official SST-2 train.tsv formal fit (60,612) and internal valid (6,737)
splits. Never reads dev.tsv, test.tsv, or any external dataset, and never modifies
any existing frozen file or run directory.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import torch
from torch import Tensor
from torch.nn import functional as F
from polarenc import runner

from . import paf_analysis, paf_head, replay
from .attention import weight_rows
from .formal_audit import _check_path, verify_seal
from .formal_protocol import fitting_data
from .formal_state import binding, cell_directory, require
from .pilot_protocol import data_binding, file_sha256

VERSION = 'pa-f-backbone-leakage-diag-v1'
RIDGE = 1e-3
GRAD_L2_TOL = 1e-7
STD_FLOOR = 1e-4
MAX_ITER = 200
LBFGS_HISTORY = 50
T95_DF9 = float(paf_analysis.T95)
ARMS_3 = ('signed-pow2_l1', 'magnitude-pow2_l1', 'signed-max_gap2')
BUCKETS = (
    ('1', 1, 1),
    ('2-3', 2, 3),
    ('4-7', 4, 7),
    ('8-15', 8, 15),
    ('16-31', 16, 31),
    ('32+', 32, 10_000),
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


def _auroc(z: Tensor, y: Tensor) -> float:
    order = torch.argsort(z)
    zs, ys = z[order], y[order]
    ranks = torch.arange(1, len(z) + 1, dtype=torch.float64)
    _, inv, cnt = torch.unique_consecutive(zs, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        starts = torch.cumsum(cnt, 0) - cnt
        ranks = (starts.double() + (cnt.double() + 1.0) / 2.0)[inv]
    n_pos = int(y.sum().item())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    return (ranks[ys == 1].sum().item() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _oracle_temp_nll(z: Tensor, sign: Tensor) -> tuple[float, float]:
    # Coarse log grid + golden-section refinement on log(T).
    log_ts = torch.linspace(-1.5, 2.5, 41, dtype=torch.float64)
    nlls = [torch.logaddexp(torch.zeros_like(z), -sign * (z / math.exp(lt.item()))).mean().item() for lt in log_ts]
    best_i = min(range(len(nlls)), key=lambda i: nlls[i])
    lo = log_ts[max(0, best_i - 1)].item()
    hi = log_ts[min(len(log_ts) - 1, best_i + 1)].item()
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(25):
        m1 = hi - phi * (hi - lo)
        m2 = lo + phi * (hi - lo)
        f1 = torch.logaddexp(torch.zeros_like(z), -sign * (z / math.exp(m1))).mean().item()
        f2 = torch.logaddexp(torch.zeros_like(z), -sign * (z / math.exp(m2))).mean().item()
        if f1 < f2:
            hi = m2
        else:
            lo = m1
    t = math.exp(0.5 * (lo + hi))
    nll = torch.logaddexp(torch.zeros_like(z), -sign * (z / t)).mean().item()
    return nll, t


def _metrics_from_margins(z: Tensor, y: Tensor, *, with_temp: bool = False) -> dict:
    sign = 2.0 * y - 1.0
    pred = (z > 0).double()
    correct = int((pred == y).sum().item())
    n = len(y)
    acc = correct / n * 100.0
    losses = torch.logaddexp(torch.zeros_like(z), -sign * z)
    nll = losses.mean().item()
    wrong = pred != y
    wrong_nll = losses[wrong].mean().item() if wrong.any().item() else 0.0
    prob = z.sigmoid()
    brier = (prob - y).square().mean().item()
    auc = _auroc(z, y)
    out = {
        'correct': correct,
        'n': n,
        'acc_pp': acc,
        'nll': nll,
        'wrong_nll': wrong_nll,
        'brier': brier,
        'auroc': auc,
        'mean_abs_z': z.abs().mean().item(),
    }
    if with_temp:
        t_nll, temp = _oracle_temp_nll(z, sign)
        out['oracle_temp_nll'] = t_nll
        out['oracle_temp'] = temp
    return out


def _row_l2_norm(x: Tensor) -> Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _cosine_mean(a: Tensor, b: Tensor) -> float:
    na = a.norm(dim=-1)
    nb = b.norm(dim=-1)
    valid = (na > 1e-12) & (nb > 1e-12)
    if not valid.any().item():
        return float('nan')
    return ((a[valid] * b[valid]).sum(-1) / (na[valid] * nb[valid])).mean().item()


def _linear_r2(src_fit: Tensor, dst_fit: Tensor, src_val: Tensor, dst_val: Tensor, ridge: float = 1e-2) -> float:
    xm = src_fit.mean(0, keepdim=True)
    ym = dst_fit.mean(0, keepdim=True)
    xc = src_fit - xm
    yc = dst_fit - ym
    d = xc.shape[1]
    gram = xc.T @ xc
    gram.diagonal().add_(ridge)
    w = torch.linalg.solve(gram, xc.T @ yc)
    pred = (src_val - xm) @ w + ym
    ss_res = (dst_val - pred).square().sum().item()
    ss_tot = (dst_val - dst_val.mean(0, keepdim=True)).square().sum().item()
    return 1.0 - ss_res / ss_tot


def _spectrum(x: Tensor) -> dict:
    xc = x - x.mean(0, keepdim=True)
    cov = (xc.T @ xc) / x.shape[0]
    evals = torch.linalg.eigvalsh(cov).clamp_min(0).flip(0)
    p = evals / evals.sum()
    ent = -(p[p > 0] * p[p > 0].log()).sum().item()
    return {
        'eff_rank': math.exp(ent),
        'top1_pct': p[0].item() * 100.0,
        'top10_pct': p[:10].sum().item() * 100.0,
        'top50_pct': p[:50].sum().item() * 100.0,
        'eig0_over_eig255': (evals[0] / evals[255].clamp_min(1e-12)).item(),
    }


def _objective(x: Tensor, sign: Tensor, theta: Tensor, ridge: float) -> tuple[Tensor, Tensor]:
    w, b = theta[:-1], theta[-1]
    nm = -sign * (x.mv(w) + b)
    res = -sign * nm.sigmoid() / x.shape[0]
    loss = torch.logaddexp(nm.new_zeros(()), nm).mean() + (0.5 * ridge) * w.dot(w)
    grad = torch.cat((x.T.mv(res) + ridge * w, res.sum().reshape(1)))
    return loss, grad


@torch.no_grad()
def _fit_logistic(x_fit: Tensor, y_fit: Tensor, ridge: float = RIDGE) -> tuple[Tensor, Tensor, dict]:
    """Exact CPU FP64 preconditioned L-BFGS (+ optional exact Newton polish) matching paf_head."""
    sign = 2.0 * y_fit - 1.0
    n, d = x_fit.shape
    hess = x_fit.new_empty((d + 1, d + 1))
    hess[:d, :d] = (x_fit.T @ x_fit).mul_(0.25 / n)
    hess.diagonal()[:d].add_(ridge)
    cross = x_fit.mean(0).mul_(0.25)
    hess[:d, d] = hess[d, :d] = cross
    hess[d, d] = 0.25
    chol = torch.linalg.cholesky(hess)
    inv_chol = torch.linalg.solve_triangular(chol, torch.eye(d + 1, dtype=x_fit.dtype), upper=False)

    u = x_fit.new_zeros(d + 1)
    opt = torch.optim.LBFGS(
        [u], max_iter=MAX_ITER, max_eval=2 * MAX_ITER, history_size=LBFGS_HISTORY,
        tolerance_grad=1e-10, tolerance_change=1e-16, line_search_fn='strong_wolfe',
    )

    @torch.no_grad()
    def closure() -> Tensor:
        loss, grad = _objective(x_fit, sign, inv_chol.T.mv(u), ridge)
        u.grad = inv_chol.mv(grad)
        return loss

    opt.step(closure)
    theta = inv_chol.T.mv(u)
    loss, grad = _objective(x_fit, sign, theta, ridge)
    grad_l2 = grad.norm().item()
    polish_steps = 0
    if grad_l2 > GRAD_L2_TOL:
        logits = x_fit.mv(theta[:d]) + theta[d]
        curv = (logits.sigmoid() * (-logits).sigmoid()) / n
        h_new = x_fit.new_zeros((d + 1, d + 1))
        gram = h_new[:d, :d]
        c_vec = x_fit.new_zeros(d)
        for rows, cv in zip(x_fit.split(4096), curv.split(4096)):
            w_rows = rows * cv.sqrt().unsqueeze(1)
            gram.addmm_(w_rows.T, w_rows)
            c_vec.addmv_(rows.T, cv)
        gram.diagonal().add_(ridge)
        h_new[:d, d] = h_new[d, :d] = c_vec
        h_new[d, d] = curv.sum()
        ch, info = torch.linalg.cholesky_ex(h_new)
        if info.item() == 0:
            cand = theta - torch.cholesky_solve(grad.unsqueeze(1), ch).squeeze(1)
            nl, ng = _objective(x_fit, sign, cand, ridge)
            if ng.norm().item() < grad_l2 and nl.item() <= loss.item() + 8 * math.ulp(max(1.0, abs(loss.item()))):
                theta, loss, grad = cand, nl, ng
                grad_l2 = grad.norm().item()
                polish_steps = 1
    require(grad_l2 <= GRAD_L2_TOL, f'probe did not meet gradient gate: grad_l2={grad_l2:.3e} (d={d}, ridge={ridge})')
    w, b = theta[:-1].clone(), theta[-1].clone()
    return w, b, {
        'grad_l2': grad_l2,
        'objective': loss.item(),
        'weight_l2': w.norm().item(),
        'polish_steps': polish_steps,
    }


def _standardize_per_arm(xf: Tensor, xv: Tensor) -> tuple[Tensor, Tensor]:
    m = xf.mean(0)
    s = xf.std(0, unbiased=False).clamp_min(STD_FLOOR)
    return (xf - m) / s, (xv - m) / s


def _probe(xf_raw: Tensor, yf: Tensor, xv_raw: Tensor, yv: Tensor, *,
           ridge: float = RIDGE, row_norm: bool = False, with_temp: bool = False) -> tuple[dict, Tensor, Tensor]:
    xf, xv = xf_raw.double(), xv_raw.double()
    if row_norm:
        xf, xv = _row_l2_norm(xf), _row_l2_norm(xv)
    xf_s, xv_s = _standardize_per_arm(xf, xv)
    w, b, rec = _fit_logistic(xf_s, yf, ridge=ridge)
    zf = xf_s.mv(w) + b
    zv = xv_s.mv(w) + b
    fit_m = _metrics_from_margins(zf, yf, with_temp=False)
    val_m = _metrics_from_margins(zv, yv, with_temp=with_temp)
    return {
        'fit_acc_pp': fit_m['acc_pp'],
        'fit_nll': fit_m['nll'],
        'val': val_m,
        'gap_acc_pp': val_m['acc_pp'] - fit_m['acc_pp'],
        'gap_nll': val_m['nll'] - fit_m['nll'],
        'receipt': rec,
    }, zf, zv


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
        if cell['arm'] not in ARMS_3:
            continue
        receipt = cell_directory(training, cell) / 'certificate.json'
        _check_path(receipt)
        require(binding(receipt) == cert, f'bad certificate: {receipt}')
        by_key[(cell['seed'], cell['arm'])] = (cell, cert)
    require(len(by_key) == 30, f'expected 30 sources across 3 arms, got {len(by_key)}')
    return train, by_key


@torch.inference_mode()
def _extract_pathway(model, split, device, *, with_folded: bool, batch_size: int = 64) -> tuple[dict[str, Tensor], int]:
    """Extract pooled 512d representations along the entire block and verify native head correct count."""
    ids_all, mask_all, labels_all = split.tokens, split.mask, split.labels
    n = len(ids_all)
    tags = ('native', 'folded') if with_folded else ('native',)
    keys = ['mean_V', 'mean_emb']
    for t in tags:
        keys.extend([f'ctx_{t}', f'res_{t}', f'ffn_{t}', f'deep_{t}'])
    with torch.inference_mode(False):
        out = {k: torch.empty((n, 512), dtype=torch.float32) for k in keys}
    block = model.block
    attn = block.attn
    mapping = model.mapping
    native_correct = 0

    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        ids = ids_all[start:stop].to(device)
        mask = mask_all[start:stop].to(device)
        ids_p, mask_p = model._pad_to_width(ids, mask)
        emb = model.embed(model._embed_u(ids_p, mask_p), mask_p)[0]  # [T,B,L,128]
        u_q, u_k, v = attn.project(block.attn_norm(emb), mask_p)
        q = attn.q_quantizer(u_q, mask_p)[0]
        k = attn.k_quantizer(u_k, mask_p)[0]
        invalid = ~mask_p[None, :, None, :, None]
        q, k, v = (x.masked_fill(invalid, 0) for x in (q, k, v))
        legal = (mask_p[:, :, None] & mask_p[:, None, :])[None, :, None]
        has_keys = legal.any(dim=-1, keepdim=True)
        lq = mask_p.sum(dim=-1)  # [B]

        def pool_5d(t: Tensor) -> Tensor:
            return (t.sum(dim=-2) / lq[None, :, None, None]).transpose(0, 1).flatten(1).cpu()

        def pool_4d(t: Tensor) -> Tensor:
            return (t.sum(dim=2) / lq[None, :, None]).transpose(0, 1).flatten(1).cpu()

        out['mean_V'][start:stop].copy_(pool_5d(v))
        out['mean_emb'][start:stop].copy_(pool_4d(emb))

        pairs = [('native', q, k)]
        if with_folded:
            pairs.append(('folded', q.abs(), k.abs()))
        for tag, qq, kk in pairs:
            sc = (qq @ kk.transpose(-2, -1)).masked_fill(~legal, 0)
            w = weight_rows(sc, legal, mapping, attn.head_width)
            ctx = (w @ v).masked_fill(~has_keys, 0)
            out[f'ctx_{tag}'][start:stop].copy_(pool_5d(ctx))
            mixed = attn.out(ctx.transpose(2, 3).flatten(3)).masked_fill(~mask_p[None, :, :, None], 0)
            res = emb + mixed
            out[f'res_{tag}'][start:stop].copy_(pool_4d(res))
            ffn = (res + block.fc2(F.gelu(block.fc1(block.ff_norm(res))))).masked_fill(~mask_p[None, :, :, None], 0)
            out[f'ffn_{tag}'][start:stop].copy_(pool_4d(ffn))
            deep = model.deep(model.deep_projection(ffn), mask_p)[0]
            pooled_deep = (deep.sum(dim=2) / lq[None, :, None]).transpose(0, 1).flatten(1)
            out[f'deep_{tag}'][start:stop].copy_(pooled_deep.cpu())
            if tag == 'native':
                logits = model.head(pooled_deep)
                preds = (logits[:, 1] > logits[:, 0]).long().cpu()
                native_correct += int((preds == labels_all[start:stop]).sum().item())

    return out, native_correct


def _bucket_stats(rs: Tensor, rm: Tensor, zs: Tensor, zm: Tensor, yv: Tensor,
                  rs_f: Tensor, rm_f: Tensor, zsf: Tensor, zmf: Tensor, yf: Tensor,
                  val_lens: Tensor, fit_lens: Tensor) -> dict:
    z_ens = zs / zs.std() + zm / zm.std()
    out = {}
    for name, lo, hi in BUCKETS:
        vm = (val_lens >= lo) & (val_lens <= hi)
        fm = (fit_lens >= lo) & (fit_lens <= hi)
        yb = yv[vm]
        sb = 2.0 * yb - 1.0
        zsb, zmb, zeb = zs[vm], zm[vm], z_ens[vm]
        ps, pm = (zsb > 0).double(), (zmb > 0).double()
        out[name] = {
            'n_val': int(vm.sum().item()),
            'n_fit': int(fm.sum().item()),
            's_val_acc': (ps == yb).float().mean().item() * 100.0,
            'm_val_acc': (pm == yb).float().mean().item() * 100.0,
            'ens_val_acc': (((zeb > 0).double() == yb).float().mean().item() * 100.0),
            's_fit_acc': (((zsf[fm] > 0).double() == yf[fm]).float().mean().item() * 100.0),
            'm_fit_acc': (((zmf[fm] > 0).double() == yf[fm]).float().mean().item() * 100.0),
            's_auroc': _auroc(zsb, yb),
            'm_auroc': _auroc(zmb, yb),
            's_nll': torch.logaddexp(torch.zeros_like(zsb), -sb * zsb).mean().item(),
            'm_nll': torch.logaddexp(torch.zeros_like(zmb), -sb * zmb).mean().item(),
            's_abs_z': zsb.abs().mean().item(),
            'm_abs_z': zmb.abs().mean().item(),
            's_rms': rs[vm].square().mean().sqrt().item(),
            'm_rms': rm[vm].square().mean().sqrt().item(),
            'flips_pct': (ps != pm).float().mean().item() * 100.0,
        }
    return out


def _length_rms(x: Tensor, lens: Tensor) -> dict[str, float]:
    xd = x.double()
    return {
        name: xd[(lens >= lo) & (lens <= hi)].square().mean().sqrt().item()
        for name, lo, hi in BUCKETS
    }


def _run_seed(seed: int, train_plan: dict, sources: dict, data, training_dir: Path, paf_dir: Path, device) -> dict:
    t0 = time.monotonic()
    yf = data.train.labels.double()
    yv = data.valid.labels.double()
    fit_lens = data.train.mask.sum(dim=1)
    val_lens = data.valid.mask.sum(dim=1)

    # ---------- PART A: PA-F 10-seed supplementary audit on frozen pa-f-v1 ----------
    u_dir = paf_dir / 'units' / str(seed)
    probe = torch.load(u_dir / 'probe.pt', map_location='cpu', weights_only=True)
    paf_fit = torch.load(u_dir / 'fit.pt', map_location='cpu', weights_only=True)
    paf_val = torch.load(u_dir / 'internal.pt', map_location='cpu', weights_only=True)
    require(torch.equal(paf_fit['ids'], data.train.ids) and torch.equal(paf_val['ids'], data.valid.ids),
            'PA-F cache row order mismatch')
    c, sc = probe['center'], probe['scale']
    ws, bs = probe['weights']['signed']
    wm, bm = probe['weights']['folded']

    rs_f, rm_f = paf_fit['signed'].double(), paf_fit['folded'].double()
    rs_v, rm_v = paf_val['signed'].double(), paf_val['folded'].double()
    xs_f, xm_f = (rs_f - c) / sc, (rm_f - c) / sc
    xs_v, xm_v = (rs_v - c) / sc, (rm_v - c) / sc
    zsf, zmf = xs_f.mv(ws) + bs, xm_f.mv(wm) + bm
    zsv, zmv = xs_v.mv(ws) + bs, xm_v.mv(wm) + bm

    part_a = {
        'saved_signed_fit': _metrics_from_margins(zsf, yf),
        'saved_folded_fit': _metrics_from_margins(zmf, yf),
        'saved_signed_val': _metrics_from_margins(zsv, yv, with_temp=True),
        'saved_folded_val': _metrics_from_margins(zmv, yv, with_temp=True),
        'saved_weight_l2': {'signed': ws.norm().item(), 'folded': wm.norm().item()},
        'raw_rms_val': {'signed': rs_v.square().mean().sqrt().item(), 'folded': rm_v.square().mean().sqrt().item()},
        'std_var_val': {'signed': xs_v.var(dim=0, unbiased=False).mean().item(),
                        'folded': xm_v.var(dim=0, unbiased=False).mean().item()},
        'cos_pooled_val': _cosine_mean(rs_v, rm_v),
        'corr_margins_val': torch.corrcoef(torch.stack([zsv, zmv]))[0, 1].item(),
        'z_norm_ensemble_val': _metrics_from_margins(zsv / zsv.std() + zmv / zmv.std(), yv, with_temp=True),
        'buckets': _bucket_stats(rs_v, rm_v, zsv, zmv, yv, rs_f, rm_f, zsf, zmf, yf, val_lens, fit_lens),
        'spectrum': {'signed': _spectrum(rs_f), 'folded': _spectrum(rm_f)},
        'cross_linear_r2_val': {
            'folded_to_signed': _linear_r2(rm_f, rs_f, rm_v, rs_v),
            'signed_to_folded': _linear_r2(rs_f, rm_f, rs_v, rm_v),
        },
        'controls': {},
    }

    # Controls: per-arm scaling (ridge 1e-3, 1e-2, 1e-1), row-L2 normalization, and joint 1024d [S, M]
    for r in (1e-3, 1e-2, 1e-1):
        ps_r, _, _ = _probe(paf_fit['signed'], yf, paf_val['signed'], yv, ridge=r)
        pm_r, _, _ = _probe(paf_fit['folded'], yf, paf_val['folded'], yv, ridge=r)
        part_a['controls'][f'per_arm_ridge_{r:g}'] = {'signed': ps_r, 'folded': pm_r}

    ps_rn, _, _ = _probe(paf_fit['signed'], yf, paf_val['signed'], yv, ridge=RIDGE, row_norm=True)
    pm_rn, _, _ = _probe(paf_fit['folded'], yf, paf_val['folded'], yv, ridge=RIDGE, row_norm=True)
    part_a['controls']['row_l2norm_ridge_1e-3'] = {'signed': ps_rn, 'folded': pm_rn}

    joint_sm, _, _ = _probe(
        torch.cat([paf_fit['signed'], paf_fit['folded']], dim=1), yf,
        torch.cat([paf_val['signed'], paf_val['folded']], dim=1), yv,
        ridge=RIDGE,
    )
    part_a['controls']['joint_1024d_signed_folded'] = joint_sm

    # ---------- PART B: Backbone-leakage diagnostic across 3 frozen PA2 arms ----------
    part_b = {}
    for arm in ARMS_3:
        cell, cert = sources[(seed, arm)]
        job, ckpt_state = replay._checkpoint(training_dir, train_plan, cell, cert)
        with torch.random.fork_rng(devices=[]):
            model = job.model(train_plan['fit']['vocab_size'])
        model.load_state_dict(ckpt_state, strict=True)
        model.to(device).eval().requires_grad_(False)

        with_folded = (arm != 'magnitude-pow2_l1')
        f_feats, _ = _extract_pathway(model, data.train, device, with_folded=with_folded, batch_size=64)
        v_feats, native_val_correct = _extract_pathway(model, data.valid, device, with_folded=with_folded, batch_size=64)
        require(native_val_correct == cert['correct'],
                f'native head mismatch on seed={seed} arm={arm}: got {native_val_correct} vs cert {cert["correct"]}')

        if arm == 'signed-pow2_l1':
            # Verify exact feature parity with frozen PA-F cache!
            max_diff_s = (v_feats['ctx_native'] - paf_val['signed']).abs().max().item()
            max_diff_m = (v_feats['ctx_folded'] - paf_val['folded']).abs().max().item()
            require(max_diff_s <= 1e-5 and max_diff_m <= 1e-5,
                    f'PA-F feature parity failed: s={max_diff_s}, m={max_diff_m}')
        else:
            max_diff_s = max_diff_m = None

        mv_f, mv_v = f_feats['mean_V'].double(), v_feats['mean_V'].double()
        me_f, me_v = f_feats['mean_emb'].double(), v_feats['mean_emb'].double()
        cn_f, cn_v = f_feats['ctx_native'].double(), v_feats['ctx_native'].double()

        geom = {
            'cos_meanV_ctx_native': _cosine_mean(mv_v, cn_v),
            'r2_meanV_to_ctx_native': _linear_r2(mv_f, cn_f, mv_v, cn_v),
            'r2_meanEmb_to_ctx_native': _linear_r2(me_f, cn_f, me_v, cn_v),
            'r2_ctx_native_to_meanV': _linear_r2(cn_f, mv_f, cn_v, mv_v),
            'ctx_native_rms_by_len': _length_rms(v_feats['ctx_native'], val_lens),
            'meanV_rms_by_len': _length_rms(v_feats['mean_V'], val_lens),
            'paf_cache_max_abs_diff': {'signed': max_diff_s, 'folded': max_diff_m},
        }
        if with_folded:
            cf_f, cf_v = f_feats['ctx_folded'].double(), v_feats['ctx_folded'].double()
            geom.update({
                'cos_meanV_ctx_folded': _cosine_mean(mv_v, cf_v),
                'cos_ctx_native_ctx_folded': _cosine_mean(cn_v, cf_v),
                'r2_meanV_to_ctx_folded': _linear_r2(mv_f, cf_f, mv_v, cf_v),
                'r2_meanEmb_to_ctx_folded': _linear_r2(me_f, cf_f, me_v, cf_v),
                'r2_ctx_folded_to_meanV': _linear_r2(cf_f, mv_f, cf_v, mv_v),
                'ctx_folded_rms_by_len': _length_rms(v_feats['ctx_folded'], val_lens),
            })

        probes = {}
        probes['mean_V'] = _probe(f_feats['mean_V'], yf, v_feats['mean_V'], yv)[0]
        probes['mean_emb'] = _probe(f_feats['mean_emb'], yf, v_feats['mean_emb'], yv)[0]

        tags = ('native', 'folded') if with_folded else ('native',)
        for tag in tags:
            ctx_f, ctx_v = f_feats[f'ctx_{tag}'], v_feats[f'ctx_{tag}']
            probes[f'ctx_{tag}'] = _probe(ctx_f, yf, ctx_v, yv, with_temp=True)[0]
            probes[f'ctx_{tag}_rownorm'] = _probe(ctx_f, yf, ctx_v, yv, row_norm=True)[0]
            # Symmetric frozen-Wo-free backbone-controlled 1024d probes
            probes[f'cat_meanV_ctx_{tag}'] = _probe(
                torch.cat([f_feats['mean_V'], ctx_f], dim=1), yf,
                torch.cat([v_feats['mean_V'], ctx_v], dim=1), yv,
            )[0]
            probes[f'cat_meanEmb_ctx_{tag}'] = _probe(
                torch.cat([f_feats['mean_emb'], ctx_f], dim=1), yf,
                torch.cat([v_feats['mean_emb'], ctx_v], dim=1), yv,
            )[0]
            probes[f'cat_meanEmb_rownorm_ctx_{tag}'] = _probe(
                torch.cat([f_feats['mean_emb'], _row_l2_norm(ctx_f.double()).float()], dim=1), yf,
                torch.cat([v_feats['mean_emb'], _row_l2_norm(ctx_v.double()).float()], dim=1), yv,
            )[0]
            # Full frozen pathway probes (512d)
            probes[f'res_{tag}'] = _probe(f_feats[f'res_{tag}'], yf, v_feats[f'res_{tag}'], yv)[0]
            probes[f'ffn_{tag}'] = _probe(f_feats[f'ffn_{tag}'], yf, v_feats[f'ffn_{tag}'], yv)[0]
            probes[f'deep_{tag}'] = _probe(f_feats[f'deep_{tag}'], yf, v_feats[f'deep_{tag}'], yv)[0]

        part_b[arm] = {
            'best_epoch': cert['best_epoch'],
            'native_head_correct': native_val_correct,
            'native_head_acc_pp': native_val_correct / len(yv) * 100.0,
            'geometry': geom,
            'probes': probes,
        }
        del model, f_feats, v_feats
        torch.cuda.empty_cache()

    return {
        'version': VERSION,
        'seed': seed,
        'elapsed_seconds': time.monotonic() - t0,
        'part_a': part_a,
        'part_b': part_b,
    }


def _summarize(units: list[dict]) -> dict:
    assert [u['seed'] for u in units] == list(range(10))

    # Part A summary
    a_summary = {
        'saved_signed_fit_acc': _mean([u['part_a']['saved_signed_fit']['acc_pp'] for u in units]),
        'saved_folded_fit_acc': _mean([u['part_a']['saved_folded_fit']['acc_pp'] for u in units]),
        'saved_signed_fit_nll': _mean([u['part_a']['saved_signed_fit']['nll'] for u in units]),
        'saved_folded_fit_nll': _mean([u['part_a']['saved_folded_fit']['nll'] for u in units]),
        'saved_signed_val': {k: _mean([u['part_a']['saved_signed_val'][k] for u in units])
                             for k in ('acc_pp', 'nll', 'wrong_nll', 'brier', 'auroc', 'mean_abs_z', 'oracle_temp_nll', 'oracle_temp')},
        'saved_folded_val': {k: _mean([u['part_a']['saved_folded_val'][k] for u in units])
                             for k in ('acc_pp', 'nll', 'wrong_nll', 'brier', 'auroc', 'mean_abs_z', 'oracle_temp_nll', 'oracle_temp')},
        'z_norm_ensemble_val': {k: _mean([u['part_a']['z_norm_ensemble_val'][k] for u in units])
                                for k in ('acc_pp', 'nll', 'auroc', 'oracle_temp_nll', 'oracle_temp')},
        'cos_pooled_val': _mean([u['part_a']['cos_pooled_val'] for u in units]),
        'corr_margins_val': _mean([u['part_a']['corr_margins_val'] for u in units]),
        'spectrum': {
            arm: {k: _mean([u['part_a']['spectrum'][arm][k] for u in units])
                  for k in ('eff_rank', 'top1_pct', 'top10_pct', 'top50_pct', 'eig0_over_eig255')}
            for arm in ('signed', 'folded')
        },
        'cross_linear_r2_val': {
            k: _mean([u['part_a']['cross_linear_r2_val'][k] for u in units])
            for k in ('folded_to_signed', 'signed_to_folded')
        },
        'buckets': {},
        'controls': {},
    }
    for name, _, _ in BUCKETS:
        b = [u['part_a']['buckets'][name] for u in units]
        a_summary['buckets'][name] = {
            'n_val': b[0]['n_val'],
            'n_fit': b[0]['n_fit'],
            **{k: _mean([x[k] for x in b]) for k in b[0] if k not in ('n_val', 'n_fit')},
            's_minus_m_acc_pp': _paired_ci95([x['s_val_acc'] - x['m_val_acc'] for x in b]),
            's_minus_m_auroc': _paired_ci95([x['s_auroc'] - x['m_auroc'] for x in b]),
            's_minus_m_nll': _paired_ci95([x['s_nll'] - x['m_nll'] for x in b]),
        }

    for cname in ('per_arm_ridge_0.001', 'per_arm_ridge_0.01', 'per_arm_ridge_0.1', 'row_l2norm_ridge_1e-3'):
        a_summary['controls'][cname] = {
            arm: {
                'fit_acc_pp': _mean([u['part_a']['controls'][cname][arm]['fit_acc_pp'] for u in units]),
                'val_acc_pp': _mean([u['part_a']['controls'][cname][arm]['val']['acc_pp'] for u in units]),
                'val_nll': _mean([u['part_a']['controls'][cname][arm]['val']['nll'] for u in units]),
                'val_auroc': _mean([u['part_a']['controls'][cname][arm]['val']['auroc'] for u in units]),
            }
            for arm in ('signed', 'folded')
        }
        a_summary['controls'][cname]['s_minus_m_acc_pp'] = _paired_ci95([
            u['part_a']['controls'][cname]['signed']['val']['acc_pp']
            - u['part_a']['controls'][cname]['folded']['val']['acc_pp']
            for u in units
        ])
        a_summary['controls'][cname]['s_minus_m_auroc'] = _paired_ci95([
            u['part_a']['controls'][cname]['signed']['val']['auroc']
            - u['part_a']['controls'][cname]['folded']['val']['auroc']
            for u in units
        ])
    a_summary['controls']['joint_1024d_signed_folded'] = {
        'fit_acc_pp': _mean([u['part_a']['controls']['joint_1024d_signed_folded']['fit_acc_pp'] for u in units]),
        'val_acc_pp': _mean([u['part_a']['controls']['joint_1024d_signed_folded']['val']['acc_pp'] for u in units]),
        'val_nll': _mean([u['part_a']['controls']['joint_1024d_signed_folded']['val']['nll'] for u in units]),
        'val_auroc': _mean([u['part_a']['controls']['joint_1024d_signed_folded']['val']['auroc'] for u in units]),
        'gain_over_signed_pp': _paired_ci95([
            u['part_a']['controls']['joint_1024d_signed_folded']['val']['acc_pp']
            - u['part_a']['saved_signed_val']['acc_pp']
            for u in units
        ]),
    }

    # Part B summary
    b_summary = {}
    for arm in ARMS_3:
        items = [u['part_b'][arm] for u in units]
        probe_names = list(items[0]['probes'].keys())
        p_sum = {}
        for pn in probe_names:
            p_sum[pn] = {
                'fit_acc_pp': _mean([it['probes'][pn]['fit_acc_pp'] for it in items]),
                'val_acc_pp': _mean([it['probes'][pn]['val']['acc_pp'] for it in items]),
                'gap_acc_pp': _mean([it['probes'][pn]['gap_acc_pp'] for it in items]),
                'val_nll': _mean([it['probes'][pn]['val']['nll'] for it in items]),
                'val_auroc': _mean([it['probes'][pn]['val']['auroc'] for it in items]),
                'weight_l2': _mean([it['probes'][pn]['receipt']['weight_l2'] for it in items]),
            }
        g0 = items[0]['geometry']
        g_sum = {}
        for k, v in g0.items():
            if isinstance(v, (int, float)):
                g_sum[k] = _mean([it['geometry'][k] for it in items])
            elif isinstance(v, dict) and k.endswith('_by_len'):
                g_sum[k] = {bk: _mean([it['geometry'][k][bk] for it in items]) for bk in v}

        # Key paired contrasts within arm
        paired = {
            'ctx_native_minus_meanV_pp': _paired_ci95([
                it['probes']['ctx_native']['val']['acc_pp'] - it['probes']['mean_V']['val']['acc_pp'] for it in items
            ]),
            'cat_meanV_native_minus_meanV_pp': _paired_ci95([
                it['probes']['cat_meanV_ctx_native']['val']['acc_pp'] - it['probes']['mean_V']['val']['acc_pp'] for it in items
            ]),
            'cat_meanEmb_native_minus_meanEmb_pp': _paired_ci95([
                it['probes']['cat_meanEmb_ctx_native']['val']['acc_pp'] - it['probes']['mean_emb']['val']['acc_pp'] for it in items
            ]),
            'cat_meanEmb_rownorm_native_minus_meanEmb_pp': _paired_ci95([
                it['probes']['cat_meanEmb_rownorm_ctx_native']['val']['acc_pp'] - it['probes']['mean_emb']['val']['acc_pp'] for it in items
            ]),
            'res_native_minus_meanEmb_pp': _paired_ci95([
                it['probes']['res_native']['val']['acc_pp'] - it['probes']['mean_emb']['val']['acc_pp'] for it in items
            ]),
            'deep_native_minus_ffn_native_pp': _paired_ci95([
                it['probes']['deep_native']['val']['acc_pp'] - it['probes']['ffn_native']['val']['acc_pp'] for it in items
            ]),
        }
        if 'ctx_folded' in items[0]['probes']:
            paired.update({
                'ctx_folded_minus_meanV_pp': _paired_ci95([
                    it['probes']['ctx_folded']['val']['acc_pp'] - it['probes']['mean_V']['val']['acc_pp'] for it in items
                ]),
                'cat_meanV_folded_minus_meanV_pp': _paired_ci95([
                    it['probes']['cat_meanV_ctx_folded']['val']['acc_pp'] - it['probes']['mean_V']['val']['acc_pp'] for it in items
                ]),
                'cat_meanEmb_folded_minus_meanEmb_pp': _paired_ci95([
                    it['probes']['cat_meanEmb_ctx_folded']['val']['acc_pp'] - it['probes']['mean_emb']['val']['acc_pp'] for it in items
                ]),
                'cat_meanV_native_minus_folded_pp': _paired_ci95([
                    it['probes']['cat_meanV_ctx_native']['val']['acc_pp']
                    - it['probes']['cat_meanV_ctx_folded']['val']['acc_pp']
                    for it in items
                ]),
                'cat_meanEmb_native_minus_folded_pp': _paired_ci95([
                    it['probes']['cat_meanEmb_ctx_native']['val']['acc_pp']
                    - it['probes']['cat_meanEmb_ctx_folded']['val']['acc_pp']
                    for it in items
                ]),
                'cat_meanEmb_rownorm_native_minus_folded_pp': _paired_ci95([
                    it['probes']['cat_meanEmb_rownorm_ctx_native']['val']['acc_pp']
                    - it['probes']['cat_meanEmb_rownorm_ctx_folded']['val']['acc_pp']
                    for it in items
                ]),
                'res_native_minus_folded_pp': _paired_ci95([
                    it['probes']['res_native']['val']['acc_pp'] - it['probes']['res_folded']['val']['acc_pp'] for it in items
                ]),
                'ffn_native_minus_folded_pp': _paired_ci95([
                    it['probes']['ffn_native']['val']['acc_pp'] - it['probes']['ffn_folded']['val']['acc_pp'] for it in items
                ]),
                'deep_native_minus_folded_pp': _paired_ci95([
                    it['probes']['deep_native']['val']['acc_pp'] - it['probes']['deep_folded']['val']['acc_pp'] for it in items
                ]),
                'deep_folded_minus_ffn_folded_pp': _paired_ci95([
                    it['probes']['deep_folded']['val']['acc_pp'] - it['probes']['ffn_folded']['val']['acc_pp'] for it in items
                ]),
            })

        b_summary[arm] = {
            'native_head_acc_pp': _mean([it['native_head_acc_pp'] for it in items]),
            'best_epochs': [it['best_epoch'] for it in items],
            'geometry': g_sum,
            'probes': p_sum,
            'paired': paired,
        }

    # Cross-arm paired comparisons (end-to-end S*P vs M*P vs S*X)
    cross_arm = {}
    for left, right in (('signed-pow2_l1', 'magnitude-pow2_l1'), ('signed-max_gap2', 'signed-pow2_l1')):
        key = f'{left}__minus__{right}'
        cross_arm[key] = {
            'native_head_pp': _paired_ci95([
                u['part_b'][left]['native_head_acc_pp'] - u['part_b'][right]['native_head_acc_pp'] for u in units
            ]),
            'mean_emb_pp': _paired_ci95([
                u['part_b'][left]['probes']['mean_emb']['val']['acc_pp']
                - u['part_b'][right]['probes']['mean_emb']['val']['acc_pp'] for u in units
            ]),
            'mean_V_pp': _paired_ci95([
                u['part_b'][left]['probes']['mean_V']['val']['acc_pp']
                - u['part_b'][right]['probes']['mean_V']['val']['acc_pp'] for u in units
            ]),
            'ctx_native_pp': _paired_ci95([
                u['part_b'][left]['probes']['ctx_native']['val']['acc_pp']
                - u['part_b'][right]['probes']['ctx_native']['val']['acc_pp'] for u in units
            ]),
            'attn_gain_over_meanEmb_cat_pp': _paired_ci95([
                (u['part_b'][left]['probes']['cat_meanEmb_ctx_native']['val']['acc_pp']
                 - u['part_b'][left]['probes']['mean_emb']['val']['acc_pp'])
                - (u['part_b'][right]['probes']['cat_meanEmb_ctx_native']['val']['acc_pp']
                   - u['part_b'][right]['probes']['mean_emb']['val']['acc_pp'])
                for u in units
            ]),
            'attn_gain_over_meanEmb_res_pp': _paired_ci95([
                (u['part_b'][left]['probes']['res_native']['val']['acc_pp']
                 - u['part_b'][left]['probes']['mean_emb']['val']['acc_pp'])
                - (u['part_b'][right]['probes']['res_native']['val']['acc_pp']
                   - u['part_b'][right]['probes']['mean_emb']['val']['acc_pp'])
                for u in units
            ]),
        }

    return {
        'version': VERSION,
        'n_seeds': 10,
        'total_elapsed_seconds': sum(u['elapsed_seconds'] for u in units),
        'part_a': a_summary,
        'part_b': b_summary,
        'cross_arm': cross_arm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Run 10-seed PA-F supplementary & backbone-leakage diagnostic.')
    parser.add_argument('--train-tsv', type=Path, default=Path('PolarEncoder/data/SST-2/train.tsv'))
    parser.add_argument('--training', type=Path, default=Path('PolarAttention/results/pa2-v1-run'))
    parser.add_argument('--paf', type=Path, default=Path('PolarAttention/results/pa-f-v1'))
    parser.add_argument('--output', type=Path, default=Path('PolarAttention/results/pa-f-backbone-diag-v1'))
    args = parser.parse_args()

    out_dir = args.output.resolve()
    require(not out_dir.is_relative_to(args.training.resolve()) and not out_dir.is_relative_to(args.paf.resolve()),
            'output directory must be separate from frozen PA2/PA-F directories')
    (out_dir / 'units').mkdir(parents=True, exist_ok=True)

    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    device = torch.device('cuda:0')
    require(torch.cuda.is_available(), 'CUDA is required to match frozen PA2/PA-F runtime')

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
            print(f'[seed {seed}] loaded existing unit ({unit["elapsed_seconds"]:.1f}s)', flush=True)
        else:
            unit = _run_seed(seed, train_plan, sources, data, args.training, args.paf, device)
            runner.atomic_json(unit_path, unit)
            sp = unit['part_b']['signed-pow2_l1']
            mp = unit['part_b']['magnitude-pow2_l1']
            sx = unit['part_b']['signed-max_gap2']
            print(
                f'[seed {seed}] done in {unit["elapsed_seconds"]:.1f}s | '
                f'S*P cosV(s/m)={sp["geometry"]["cos_meanV_ctx_native"]:+.3f}/{sp["geometry"]["cos_meanV_ctx_folded"]:+.3f} '
                f'catEmb(s/m)={sp["probes"]["cat_meanEmb_ctx_native"]["val"]["acc_pp"]:.2f}/{sp["probes"]["cat_meanEmb_ctx_folded"]["val"]["acc_pp"]:.2f} | '
                f'M*P cosV={mp["geometry"]["cos_meanV_ctx_native"]:+.3f} emb/ctx/cat={mp["probes"]["mean_emb"]["val"]["acc_pp"]:.2f}/{mp["probes"]["ctx_native"]["val"]["acc_pp"]:.2f}/{mp["probes"]["cat_meanEmb_ctx_native"]["val"]["acc_pp"]:.2f} | '
                f'S*X cosV(s/m)={sx["geometry"]["cos_meanV_ctx_native"]:+.3f}/{sx["geometry"]["cos_meanV_ctx_folded"]:+.3f} emb/cat(s/m)={sx["probes"]["mean_emb"]["val"]["acc_pp"]:.2f}/{sx["probes"]["cat_meanEmb_ctx_native"]["val"]["acc_pp"]:.2f}/{sx["probes"]["cat_meanEmb_ctx_folded"]["val"]["acc_pp"]:.2f}',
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
