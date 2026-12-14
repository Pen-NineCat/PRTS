"""PA2 D3-B: single-factor Q/K backward-control paired retraining (internal diagnosis only).

All variants share the exact PA2 S×pow2_l1 architecture, parameter names, initialization,
calibration, hard forward pass, rate loss (lambda=0.50), AdamW, clip=1.0, and epoch order.
Never touches frozen PA2/D1/PA-F directories and never reads dev.tsv or test.tsv.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
from pathlib import Path
import random
import time

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from polarenc import runner

from . import d3a_grad_audit, paf_backbone_diag, replay
from .attention import PolarAttention, _check_dense_precision, _check_score_range, _mixing_stats, weight_rows
from .formal_audit import _check_path, verify_seal
from .formal_protocol import REGULARIZER, SEEDS, FormalJob, fitting_data
from .formal_state import binding, cell_directory, require
from .model import PAClassifier, _PABlock
from .pilot_protocol import data_binding, digest, file_sha256

VERSION = 'pa2-d3b-qk-bwd-v1'
VARIANTS = ('base', 'coact_bwd', 'qk_stop_embed')


def _coact_pow2_weights(scores: Tensor, q: Tensor, k: Tensor, legal: Tensor, head_width: int) -> Tensor:
    """Forward exact S×pow2_l1 weights; backward uses co-activation denominator D_coact."""
    _check_score_range('pow2_l1', head_width, scores.shape[-1], scores.dtype)
    safe = scores.masked_fill(~legal, 0)
    with torch.no_grad():
        mass_act = safe.to(torch.int64).abs().sum(dim=-1, keepdim=True)
        _, exp_act = torch.frexp((mass_act.clamp_min_(1) - 1).double())
        d_act = torch.exp2(exp_act.to(scores.dtype))

        coact = (q.detach().abs() @ k.detach().abs().transpose(-2, -1)).masked_fill(~legal, 0)
        mass_co = coact.to(torch.int64).sum(dim=-1, keepdim=True)
        _, exp_co = torch.frexp((mass_co.clamp_min_(1) - 1).double())
        d_co = torch.exp2(exp_co.to(scores.dtype))
    # Forward value is exact safe / d_act; gradient wrt scores is exact 1 / d_co.
    w_fwd = safe.detach() / d_act
    w_bwd = safe / d_co
    return w_fwd + (w_bwd - w_bwd.detach())


class D3BAttention(PolarAttention):
    """Exact PA2 PolarAttention subclass supporting single-factor Q/K backward controls."""

    def __init__(self, width: int, heads: int, steps: int, *, variant: str):
        if variant not in VARIANTS:
            raise ValueError(f'unknown D3-B variant: {variant!r}')
        super().__init__(width, heads, steps, qk_mode='signed', mapping='pow2_l1')
        self.variant = variant

    def mix(
        self, q: Tensor, k: Tensor, v: Tensor, valid_mask: Tensor, *, causal: bool, diagnostics: bool = False
    ) -> tuple[Tensor, dict | None]:
        if self.variant != 'coact_bwd':
            return super().mix(q, k, v, valid_mask, causal=causal, diagnostics=diagnostics)
        # Validate identically to PolarAttention.mix, then apply straight-through coact denominator.
        length = q.shape[-2]
        _check_dense_precision(q)
        _check_score_range(self.mapping, self.head_width, length, q.dtype)
        invalid = ~valid_mask[None, :, None, :, None]
        q, k, v = (x.masked_fill(invalid, 0) for x in (q, k, v))
        legal = valid_mask[:, :, None] & valid_mask[:, None, :]
        if causal:
            positions = torch.arange(length, device=q.device)
            legal = legal & (positions[:, None] >= positions)
        legal_broadcast = legal[None, :, None]
        scores = (q @ k.transpose(-2, -1)).masked_fill(~legal_broadcast, 0)
        weights = _coact_pow2_weights(scores, q, k, legal_broadcast, self.head_width)
        context = (weights @ v).masked_fill(~legal_broadcast.any(dim=-1, keepdim=True), 0)
        if not torch.isfinite(context).all().item():
            raise ValueError('attention context must be finite')
        stats = _mixing_stats(scores, weights, context, legal, q, k, self.qk_mode) if diagnostics else None
        return context, stats

    def forward(
        self, x: Tensor, valid_mask: Tensor, *, causal: bool = False, diagnostics: bool = False
    ) -> tuple[Tensor, Tensor, dict | None]:
        if self.variant != 'qk_stop_embed':
            return super().forward(x, valid_mask, causal=causal, diagnostics=diagnostics)
        # Forward values are bit-identical to PolarAttention.forward; only Q/K projections
        # receive detached block input so Q/K gradients do not flow back into attn_norm/embed.
        u_q_det, u_k_det, _ = self.project(x.detach(), valid_mask)
        _, _, v = self.project(x, valid_mask)
        q, q_events, q_stats = self.q_quantizer(u_q_det, valid_mask, diagnostics=diagnostics)
        k, k_events, k_stats = self.k_quantizer(u_k_det, valid_mask, diagnostics=diagnostics)
        denominator = valid_mask.sum() * self.head_width

        def rate_loss_for(events: Tensor) -> Tensor:
            rate = events.sum(dim=(1, 3, 4)) / denominator
            return (rate - 0.20).abs().mean()

        rate_loss = (rate_loss_for(q_events) + rate_loss_for(k_events)) * 0.5
        context, mixing = self.mix(q, k, v, valid_mask, causal=causal, diagnostics=diagnostics)
        mixed = self.out(context.transpose(2, 3).flatten(3)).masked_fill(~valid_mask[None, :, :, None], 0)
        if not torch.isfinite(mixed).all().item():
            raise ValueError('attention output must be finite')
        stats = None
        if diagnostics:
            stats = {
                'q': q.detach(), 'k': k.detach(), 'v': v.detach(), 'context': context.detach(),
                'q_stats': q_stats, 'k_stats': k_stats, 'mixing': mixing,
            }
        return mixed, rate_loss, stats


class _D3BBlock(_PABlock):
    def __init__(self, width: int, heads: int, steps: int, ff_width: int, variant: str):
        super().__init__(width, heads, steps, ff_width, 'signed', 'pow2_l1')
        # Replace attn without consuming extra RNG by preserving exact weight/bias init!
        d3b_attn = D3BAttention(width, heads, steps, variant=variant)
        d3b_attn.load_state_dict(self.attn.state_dict(), strict=True)
        self.attn = d3b_attn


class D3BClassifier(PAClassifier):
    """Exact PA2 S×pow2_l1 classifier with identical RNG init and configurable backward variant."""

    def __init__(self, vocab_size: int, *, variant: str, steps: int = 4, width: int = 128,
                 max_len: int = 64, heads: int = 4, ff_width: int = 256):
        if variant not in VARIANTS:
            raise ValueError(f'unknown D3-B variant: {variant!r}')
        super().__init__(vocab_size, qk_mode='signed', mapping='pow2_l1',
                         steps=steps, width=width, max_len=max_len, heads=heads, ff_width=ff_width)
        self.variant = variant
        # Swap attn module in-place with zero extra RNG draw (copying exact initialized weights).
        with torch.random.fork_rng(devices=[]):
            d3b_attn = D3BAttention(width, heads, steps, variant=variant)
        d3b_attn.load_state_dict(self.block.attn.state_dict(), strict=True)
        self.block.attn = d3b_attn


@dataclass(frozen=True, slots=True)
class D3BJob:
    seed: int
    variant: str
    regularizer: float = field(default=REGULARIZER, init=False)
    epochs: int = field(default=6, init=False)
    steps: int = field(default=4, init=False)
    width: int = field(default=128, init=False)
    heads: int = field(default=4, init=False)
    max_len: int = field(default=64, init=False)
    ff_width: int = field(default=256, init=False)
    batch_size: int = field(default=64, init=False)

    def __post_init__(self):
        if type(self.seed) is not int or self.seed not in SEEDS:
            raise ValueError('D3-B seed must be in 0..9')
        if self.variant not in VARIANTS:
            raise ValueError(f'unknown D3-B variant: {self.variant!r}')

    def model(self, vocab_size: int) -> D3BClassifier:
        with torch.device('cpu'):
            return D3BClassifier(vocab_size, variant=self.variant, steps=self.steps, width=self.width,
                                 max_len=self.max_len, heads=self.heads, ff_width=self.ff_width)


@torch.inference_mode()
def _exposure_audit(model: D3BClassifier, split, device: torch.device, batch_size: int = 64) -> dict:
    """Measure internal validation activity rates, dual-tail balance, and signed score exposure."""
    model.eval()
    e_ev = e_den = d_ev = d_den = 0
    q_pos = q_neg = q_den = k_pos = k_neg = k_den = 0
    neg_pairs = legal_pairs = 0
    for start in range(0, len(split.labels), batch_size):
        sl = slice(start, start + batch_size)
        x = split.tokens[sl].to(device)
        m = split.mask[sl].to(device)
        _, _, stats = model(x, m, details=True)
        e_ev += int(stats['embed']['event'].sum().item())
        e_den += int(stats['embed']['denominator'].sum().item())
        d_ev += int(stats['deep']['event'].sum().item())
        d_den += int(stats['deep']['denominator'].sum().item())
        qs = stats['attention']['q_stats']
        ks = stats['attention']['k_stats']
        q_pos += int(qs['pos'].sum().item()); q_neg += int(qs['neg'].sum().item()); q_den += int(qs['denominator'].sum().item())
        k_pos += int(ks['pos'].sum().item()); k_neg += int(ks['neg'].sum().item()); k_den += int(ks['denominator'].sum().item())
        mx = stats['attention']['mixing']
        neg_pairs += int(mx['score_neg'].sum().item())
        legal_pairs += int(mx['legal_pairs'].sum().item())
    q_ev = q_pos + q_neg
    k_ev = k_pos + k_neg
    return {
        'embed_rate_pct': e_ev / e_den * 100.0,
        'deep_rate_pct': d_ev / d_den * 100.0,
        'q_rate_pct': q_ev / q_den * 100.0,
        'k_rate_pct': k_ev / k_den * 100.0,
        'q_neg_share_pct': (q_neg / q_ev * 100.0) if q_ev else 0.0,
        'k_neg_share_pct': (k_neg / k_ev * 100.0) if k_ev else 0.0,
        'neg_score_pair_pct': (neg_pairs / legal_pairs * 100.0) if legal_pairs else 0.0,
    }


def _evaluate_cell(job: D3BJob, cell_dir: Path, data, device: torch.device) -> dict:
    """Evaluate a completed D3-B cell on internal validation + backbone-leakage probes + displacement."""
    rec = torch.load(cell_dir / 'resume.pt', map_location='cpu', weights_only=True)
    require(rec.get('complete') is True and rec.get('best') is not None, f'incomplete D3-B cell: {cell_dir}')

    # Reconstruct init for displacement measurement
    torch.manual_seed(job.seed)
    random.seed(job.seed)
    m_init = job.model(data.vocab_size).to(device)
    m_init.calibrate(data.calibration.tokens, data.calibration.mask, job.batch_size)
    disp_final = d3a_grad_audit.parameter_displacement(m_init, rec['model'])
    del m_init

    model = job.model(data.vocab_size).to(device)
    model.load_state_dict(rec['best']['model'], strict=True)
    model.eval().requires_grad_(False)

    exposure = _exposure_audit(model, data.valid, device, batch_size=job.batch_size)
    f_feats, _ = paf_backbone_diag._extract_pathway(model, data.train, device, with_folded=True, batch_size=64)
    v_feats, native_correct = paf_backbone_diag._extract_pathway(model, data.valid, device, with_folded=True, batch_size=64)
    require(native_correct == rec['best']['correct'],
            f'best head mismatch: {native_correct} vs {rec["best"]["correct"]}')

    yf = data.train.labels.double()
    yv = data.valid.labels.double()
    mv_v = v_feats['mean_V'].double()
    cn_v = v_feats['ctx_native'].double()
    cf_v = v_feats['ctx_folded'].double()

    probes = {
        'mean_emb': paf_backbone_diag._probe(f_feats['mean_emb'], yf, v_feats['mean_emb'], yv)[0],
        'mean_V': paf_backbone_diag._probe(f_feats['mean_V'], yf, v_feats['mean_V'], yv)[0],
        'ctx_native': paf_backbone_diag._probe(f_feats['ctx_native'], yf, v_feats['ctx_native'], yv)[0],
        'ctx_folded': paf_backbone_diag._probe(f_feats['ctx_folded'], yf, v_feats['ctx_folded'], yv)[0],
        'cat_meanEmb_ctx_native': paf_backbone_diag._probe(
            torch.cat([f_feats['mean_emb'], f_feats['ctx_native']], dim=1), yf,
            torch.cat([v_feats['mean_emb'], v_feats['ctx_native']], dim=1), yv,
        )[0],
        'cat_meanEmb_ctx_folded': paf_backbone_diag._probe(
            torch.cat([f_feats['mean_emb'], f_feats['ctx_folded']], dim=1), yf,
            torch.cat([v_feats['mean_emb'], v_feats['ctx_folded']], dim=1), yv,
        )[0],
        'res_native': paf_backbone_diag._probe(f_feats['res_native'], yf, v_feats['res_native'], yv)[0],
    }

    last_ep = rec['history'][-1]
    return {
        'seed': job.seed,
        'variant': job.variant,
        'best_epoch': rec['best']['epoch'],
        'best_val_correct': rec['best']['correct'],
        'best_val_acc_pp': rec['best']['correct'] / rec['best']['n'] * 100.0,
        'best_val_nll': rec['best']['nll'],
        'last_epoch_train_ce': last_ep['ce'],
        'last_epoch_grad_mean': last_ep['grad_mean'],
        'last_epoch_clipped_steps': last_ep['clipped_steps'],
        'last_epoch_train_steps': last_ep['train_steps'],
        'exposure': exposure,
        'cos_meanV_ctx_native': paf_backbone_diag._cosine_mean(mv_v, cn_v),
        'cos_meanV_ctx_folded': paf_backbone_diag._cosine_mean(mv_v, cf_v),
        'probes': {k: {'fit_acc_pp': v['fit_acc_pp'], 'val_acc_pp': v['val']['acc_pp'],
                       'val_nll': v['val']['nll'], 'val_auroc': v['val']['auroc']}
                   for k, v in probes.items()},
        'disp_final': {g: disp_final[g]['disp_l2'] for g in ('token_embedding', 'embed_proj', 'attn_q', 'attn_k', 'attn_v', 'attn_out', 'ffn', 'deep_proj', 'head')},
    }


def _identity(seed: int, variant: str, train_plan: dict) -> str:
    return digest({
        'version': VERSION,
        'seed': seed,
        'variant': variant,
        'fit_dataset_sha256': train_plan['fit']['dataset_sha256'],
        'fit_vocab_sha256': train_plan['fit']['vocab_sha256'],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description='PA2 D3-B single-factor Q/K backward-control retrain.')
    parser.add_argument('--train-tsv', type=Path, default=Path('PolarEncoder/data/SST-2/train.tsv'))
    parser.add_argument('--pa2-training', type=Path, default=Path('PolarAttention/results/pa2-v1-run'))
    parser.add_argument('--output', type=Path, default=Path('PolarAttention/results/pa2-v1-d3b-pilot'))
    parser.add_argument('--seeds', type=str, default='0,1,2', help='Comma-separated seeds (default: 0,1,2)')
    parser.add_argument('--variants', type=str, default='coact_bwd,qk_stop_embed',
                        help='Comma-separated variants from base,coact_bwd,qk_stop_embed')
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    variants = [v.strip() for v in args.variants.split(',') if v.strip()]
    for s in seeds:
        require(s in SEEDS, f'invalid seed: {s}')
    for v in variants:
        require(v in VARIANTS, f'invalid variant: {v}')

    out_dir = args.output.resolve()
    require(not out_dir.is_relative_to(args.pa2_training.resolve()),
            'D3-B output must be separate from frozen PA2 directory')
    out_dir.mkdir(parents=True, exist_ok=True)

    device = runner.configure_device('cuda')
    torch.zeros(1, device=device)  # Initialize CUDA allocator before runner.train resets peak stats.

    train_plan = runner.read_json(args.pa2_training / 'plan.json')
    verify_seal(args.pa2_training, train_plan)
    data = fitting_data(args.train_tsv)
    modeled = data_binding(data)
    modeled.pop('formal_train_rows_for_cost_only')
    require({**modeled, 'role': 'formal'} == train_plan['fit'], 'train.tsv binding mismatch')

    t0 = time.monotonic()
    records = []
    for seed in seeds:
        for variant in variants:
            cell_dir = out_dir / 'cells' / str(seed) / variant
            cell_dir.mkdir(parents=True, exist_ok=True)
            job = D3BJob(seed, variant)
            ident = _identity(seed, variant, train_plan)
            status = runner.train(job, data, cell_dir, ident, device, checkpoint_every=128)
            require(status == 'complete', f'D3-B cell paused unexpectedly: {cell_dir}')
            eval_path = cell_dir / 'eval_internal.json'
            if eval_path.exists():
                ev = runner.read_json(eval_path)
            else:
                ev = _evaluate_cell(job, cell_dir, data, device)
                runner.atomic_json(eval_path, ev)
            records.append(ev)
            p = ev['probes']
            print(
                f'[seed {seed} {variant:14s}] best={ev["best_val_acc_pp"]:.2f}% (ep {ev["best_epoch"]}) '
                f'grad={ev["last_epoch_grad_mean"]:.2f} ce={ev["last_epoch_train_ce"]:.4f} | '
                f'emb={p["mean_emb"]["val_acc_pp"]:.2f}% ctx_s={p["ctx_native"]["val_acc_pp"]:.2f}% '
                f'cat(s/m)={p["cat_meanEmb_ctx_native"]["val_acc_pp"]:.2f}/{p["cat_meanEmb_ctx_folded"]["val_acc_pp"]:.2f}% '
                f'cosV={ev["cos_meanV_ctx_native"]:+.3f}',
                flush=True,
            )

    summary = {
        'version': VERSION,
        'seeds': seeds,
        'variants': variants,
        'elapsed_seconds': time.monotonic() - t0,
        'cells': records,
    }
    summary_path = out_dir / 'summary.json'
    runner.atomic_json(summary_path, summary)
    print(f'Summary written to {summary_path} (sha256={file_sha256(summary_path)})', flush=True)


if __name__ == '__main__':
    main()
