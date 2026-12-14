"""PA0-v2 Step-0 gradient health, Q/K vs V+res decomposition, and cross-length audit.

Strictly read-only on PolarEncoder/data/SST-2/train.tsv (formal fit split only).
Never reads dev.tsv or test.tsv, never touches frozen v1 source or result dirs.
Writes only to PolarAttention/results/pa0-v2-grad-check/.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch
from polarenc import runner
from torch import Tensor, nn
from torch.nn import functional as F

from .d3a_grad_audit import (
    CLIP_NORM,
    GROUP_NAMES,
    _branch_ce_gradients,
    _extract_group_grads,
    _group_dot,
    _group_sq_norm,
    parameter_slices,
)
from .formal_protocol import REGULARIZER, fitting_data
from .model import PAClassifier
from .model_v2 import PAClassifierV2

VERSION = "pa0-v2-grad-check-v1"
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
BATCH_SIZE = 64
NUM_BATCHES = 32
CALIB_ROWS = 2048

ARM_SPECS: tuple[tuple[str, str, str, str], ...] = (
    # (label, version, qk_mode, mapping)
    ("v2:S×sinh_cosh", "v2", "signed", "sinh_cosh"),
    ("v2:M×sinh_cosh", "v2", "magnitude", "sinh_cosh"),
    ("v2:B×sinh_cosh", "v2", "binary", "sinh_cosh"),
    ("v2:S×softmax", "v2", "signed", "softmax"),
    ("v2:S×bipolar_softmax", "v2", "signed", "bipolar_softmax"),
    ("v2:S×sinh_cosh_pow2", "v2", "signed", "sinh_cosh_pow2"),
    ("v2:C×softmax", "v2", "continuous", "softmax"),
    ("v1:S×pow2_l1", "v1", "signed", "pow2_l1"),
    ("v1:M×pow2_l1", "v1", "magnitude", "pow2_l1"),
    ("v1:B×pow2_l1", "v1", "binary", "pow2_l1"),
    ("v1:S×max_gap2", "v1", "signed", "max_gap2"),
    ("v1:S×softmax", "v1", "signed", "softmax"),
)


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


def _build_base_state(vocab_size: int, seed: int) -> dict[str, Tensor]:
    """Build deterministic base weights shared across all v1/v2 arms for a seed."""
    torch.manual_seed(seed)
    with torch.device("cpu"):
        base = PAClassifier(
            vocab_size,
            qk_mode="signed",
            mapping="pow2_l1",
            steps=4,
            width=128,
            max_len=64,
            heads=4,
            ff_width=256,
        )
    shared = {}
    for k, v in base.state_dict().items():
        if "q_quantizer" in k or "k_quantizer" in k or k.endswith(".rho") or k.endswith(".window"):
            continue
        shared[k] = v.clone()
    return shared


def _instantiate_and_calibrate(
    version: str,
    qk_mode: str,
    mapping: str,
    vocab_size: int,
    base_state: dict[str, Tensor],
    calib_ids: Tensor,
    calib_mask: Tensor,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    cls = PAClassifierV2 if version == "v2" else PAClassifier
    with torch.device("cpu"):
        model = cls(
            vocab_size,
            qk_mode=qk_mode,
            mapping=mapping,
            steps=4,
            width=128,
            max_len=64,
            heads=4,
            ff_width=256,
        )
    missing, unexpected = model.load_state_dict(base_state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected keys loading base state: {unexpected}")
    for key in missing:
        if not (key.endswith(".rho") or key.endswith(".window")):
            raise RuntimeError(f"missing non-quantizer key: {key}")
    model = model.to(device)
    model.eval()
    calib = model.calibrate(calib_ids, calib_mask, batch_size=BATCH_SIZE)
    return model, calib


def _sample_batches(fit_split, seed: int, n_batches: int, batch_size: int) -> list[tuple[Tensor, Tensor, Tensor]]:
    g = torch.Generator().manual_seed(10000 + seed)
    perm = torch.randperm(len(fit_split.tokens), generator=g)[: n_batches * batch_size]
    batches = []
    for b in range(n_batches):
        idx = perm[b * batch_size : (b + 1) * batch_size]
        batches.append((fit_split.tokens[idx], fit_split.mask[idx], fit_split.labels[idx]))
    return batches


def _flatten_group(tensors: list[Tensor]) -> Tensor:
    return torch.cat([t.detach().double().reshape(-1) for t in tensors])


def _snr(vecs: list[Tensor]) -> float:
    mean_norm = torch.stack(vecs, dim=0).mean(dim=0).norm().item()
    avg_norm = sum(v.norm().item() for v in vecs) / len(vecs)
    return mean_norm / avg_norm if avg_norm > 0 else 0.0


def _evaluate_arm_seed(
    label: str,
    version: str,
    qk_mode: str,
    mapping: str,
    vocab_size: int,
    base_state: dict[str, Tensor],
    calib_ids: Tensor,
    calib_mask: Tensor,
    batches: list[tuple[Tensor, Tensor, Tensor]],
    device: torch.device,
) -> dict:
    model, calib = _instantiate_and_calibrate(
        version, qk_mode, mapping, vocab_size, base_state, calib_ids, calib_mask, device
    )
    groups = parameter_slices(model)
    width = model.width

    # Collect per-batch gradient stats and EP decomposition
    ep_tot_vecs: list[Tensor] = []
    ep_vres_vecs: list[Tensor] = []
    ep_qk_vecs: list[Tensor] = []
    ep_cos_vals: list[float] = []
    ce_l2_vals: list[float] = []
    clip_vals: list[float] = []
    cos_ce_fr_vals: list[float] = []
    grp_ce_norms: dict[str, list[float]] = {g: [] for g in GROUP_NAMES}

    # Pos/neg tail gradients on U_Q / U_K (first 8 batches to keep runtime fast)
    tail_pos_q, tail_neg_q, tail_pos_k, tail_neg_k = [], [], [], []

    # Mixing / length-bucket accumulators & cos(mean(V), context)
    buckets_acc: dict[str, dict[str, float]] = {
        b: {"rows": 0.0, "l1_sum": 0.0, "cancel_sum": 0.0, "max_w_sum": 0.0, "ctx_rms_sum": 0.0}
        for b in ("1", "2-7", "8-31", "32+")
    }
    cos_meanv_ctx_sum = 0.0
    cos_meanv_ctx_cnt = 0
    u_q_rms_vals: list[float] = []
    q_rate_vals: list[float] = []
    k_rate_vals: list[float] = []

    for b_idx, (ids_cpu, mask_cpu, labels_cpu) in enumerate(batches):
        ids = ids_cpu.to(device)
        mask = mask_cpu.to(device)
        labels = labels_cpu.to(device)

        # 1) Full CE backward + details
        model.zero_grad(set_to_none=True)
        logits, _, stats = model(ids, mask, details=True)
        ce = F.cross_entropy(logits, labels)
        ce.backward()
        g_ce = _extract_group_grads(groups)

        ep_tot = _flatten_group(g_ce["embed_proj"])
        ep_tot_vecs.append(ep_tot.cpu())
        ce_l2 = math.sqrt(sum(_group_sq_norm(g_ce[g]) for g in GROUP_NAMES))
        ce_l2_vals.append(ce_l2)
        for g in GROUP_NAMES:
            grp_ce_norms[g].append(math.sqrt(_group_sq_norm(g_ce[g])))

        # Diagnostics from forward
        astats = stats["attention"]
        mixing = astats["mixing"]
        for bk, bdict in mixing["buckets"].items():
            buckets_acc[bk]["rows"] += float(bdict["rows"].sum().item())
            buckets_acc[bk]["l1_sum"] += float(bdict["l1_sum"].sum().item())
            buckets_acc[bk]["cancel_sum"] += float(bdict["cancellation_sum"].sum().item())
            buckets_acc[bk]["max_w_sum"] += float(bdict["max_abs_weight_sum"].sum().item())
            buckets_acc[bk]["ctx_rms_sum"] += float(bdict["context_rms_sum"].sum().item())

        # cos(mean(V), context) over valid tokens
        v_t = astats["v"].double()          # [T,B,H,L,d_h]
        ctx_t = astats["context"].double()  # [T,B,H,L,d_h]
        m_valid = mask[None, :, None, :, None].double()
        v_len = mask.sum(dim=1).double()[None, :, None, None, None].clamp_min(1.0)
        mean_v = (v_t * m_valid).sum(dim=-2, keepdim=True) / v_len  # [T,B,H,1,d_h]
        mean_v_exp = mean_v.expand_as(ctx_t)
        dot_vc = (mean_v_exp * ctx_t).sum(dim=-1)
        norm_v = mean_v_exp.norm(dim=-1)
        norm_c = ctx_t.norm(dim=-1)
        valid_4d = mask[None, :, None, :].expand_as(dot_vc) & (norm_v > 1e-12) & (norm_c > 1e-12)
        if valid_4d.any().item():
            cos_vc = (dot_vc[valid_4d] / (norm_v[valid_4d] * norm_c[valid_4d])).sum().item()
            cos_meanv_ctx_sum += cos_vc
            cos_meanv_ctx_cnt += int(valid_4d.sum().item())

        if version == "v2":
            uqh = astats["u_q_hat"].double()
            rms_q = uqh.square().mean(dim=-1).sqrt()
            u_q_rms_vals.append(rms_q[mask[None, :, None, :].expand_as(rms_q)].mean().item())
        if astats["q_stats"] is not None:
            qs = astats["q_stats"]
            ks = astats["k_stats"]
            q_rate_vals.append(float(qs["event"].sum().item()) / float(qs["denominator"].sum().item()))
            k_rate_vals.append(float(ks["event"].sum().item()) / float(ks["denominator"].sum().item()))

        # 2) V+res only CE backward (zero Q/K grad at qkv output)
        def _attach_zero_qk(_mod, _inputs, output):
            def _zero_qk(grad: Tensor) -> Tensor:
                g0 = grad.clone()
                g0[..., : 2 * width] = 0.0
                return g0

            output.register_hook(_zero_qk)

        handle = model.block.attn.qkv.register_forward_hook(_attach_zero_qk)
        try:
            model.zero_grad(set_to_none=True)
            logits2, _ = model(ids, mask)
            F.cross_entropy(logits2, labels).backward()
            g_vres = _extract_group_grads(groups)
        finally:
            handle.remove()

        if b_idx == 0:
            if _group_sq_norm(g_vres["attn_q"]) != 0.0 or _group_sq_norm(g_vres["attn_k"]) != 0.0:
                raise RuntimeError("Q/K stop hook did not zero attn_q/attn_k gradients")
            v_diff = sum(
                (a.double() - b.double()).abs().max().item()
                for a, b in zip(g_vres["attn_v"], g_ce["attn_v"], strict=True)
            )
            if v_diff > 1e-6:
                raise RuntimeError(f"Q/K stop hook perturbed attn_v gradient: {v_diff}")

        ep_vres = _flatten_group(g_vres["embed_proj"])
        ep_qk = ep_tot - ep_vres
        ep_vres_vecs.append(ep_vres.cpu())
        ep_qk_vecs.append(ep_qk.cpu())
        nv, nq = ep_vres.norm().item(), ep_qk.norm().item()
        if nv > 1e-12 and nq > 1e-12:
            ep_cos_vals.append(float(torch.dot(ep_qk, ep_vres).item() / (nv * nq)))

        # 3) Rate loss backward for clip factor & cos(g_ce, g_fr)
        model.zero_grad(set_to_none=True)
        _, rate_loss = model(ids, mask)
        (REGULARIZER * rate_loss).backward()
        g_fr = _extract_group_grads(groups)
        fr_sq = sum(_group_sq_norm(g_fr[g]) for g in GROUP_NAMES)
        dot_all = sum(_group_dot(g_ce[g], g_fr[g]) for g in GROUP_NAMES)
        tot_sq = ce_l2 * ce_l2 + fr_sq + 2.0 * dot_all
        tot_l2 = math.sqrt(max(0.0, tot_sq))
        clip_vals.append(min(1.0, CLIP_NORM / tot_l2) if tot_l2 > 0 else 1.0)
        if ce_l2 > 0 and fr_sq > 0:
            cos_ce_fr_vals.append(dot_all / (ce_l2 * math.sqrt(fr_sq)))

        # 4) Branch pos/neg CE gradients on U_Q / U_K (first 8 batches)
        if b_idx < 8 and qk_mode != "continuous":
            br = _branch_ce_gradients(model, ids, mask, labels)
            tail_pos_q.append(br["q"]["pos_ce_grad_l2"])
            tail_neg_q.append(br["q"]["neg_ce_grad_l2"])
            tail_pos_k.append(br["k"]["pos_ce_grad_l2"])
            tail_neg_k.append(br["k"]["neg_ce_grad_l2"])

    # Controlled synthetic uniform-length sweep L in {1, 4, 16, 64}
    synth_rms: dict[str, float] = {}
    synth_l1: dict[str, float] = {}
    synth_qk_grad_norm: dict[str, float] = {}
    g_syn = torch.Generator().manual_seed(777)
    for L in (1, 4, 16, 64):
        s_ids = torch.randint(1, vocab_size, (32, L), generator=g_syn, dtype=torch.int64).to(device)
        s_mask = torch.ones((32, L), dtype=torch.bool, device=device)
        s_labels = torch.randint(0, 2, (32,), generator=g_syn, dtype=torch.int64).to(device)
        model.zero_grad(set_to_none=True)
        logits_s, _, stats_s = model(s_ids, s_mask, details=True)
        F.cross_entropy(logits_s, s_labels).backward()
        g_s = _extract_group_grads(groups)
        qk_norm = math.sqrt(_group_sq_norm(g_s["attn_q"]) + _group_sq_norm(g_s["attn_k"]))
        synth_qk_grad_norm[str(L)] = qk_norm

        ctx_s = stats_s["attention"]["context"].double()  # [T,B,H,L,d_h]
        w_s = stats_s["attention"]["mixing"]["weights"].double()
        synth_rms[str(L)] = ctx_s.square().mean(dim=-1).sqrt().mean().item()
        synth_l1[str(L)] = w_s.abs().sum(dim=-1).mean().item()

    # Summarize buckets
    bucket_summary = {}
    for bk, acc in buckets_acc.items():
        rows = max(acc["rows"], 1.0)
        bucket_summary[bk] = {
            "rows": int(acc["rows"]),
            "l1_mean": acc["l1_sum"] / rows,
            "cancel_mean": acc["cancel_sum"] / rows,
            "max_w_mean": acc["max_w_sum"] / rows,
            "ctx_rms_mean": acc["ctx_rms_sum"] / rows,
        }

    ep_qk_mean = _mean([v.norm().item() for v in ep_qk_vecs])
    ep_vres_mean = _mean([v.norm().item() for v in ep_vres_vecs])
    ep_tot_mean = _mean([v.norm().item() for v in ep_tot_vecs])

    q_cal = calib["attention"]["q"]
    k_cal = calib["attention"]["k"]
    return {
        "label": label,
        "version": version,
        "qk_mode": qk_mode,
        "mapping": mapping,
        "q_theta_mean": float(q_cal["theta"].mean().item()) if q_cal is not None else None,
        "q_window_mean": float(q_cal["window"].mean().item()) if q_cal is not None else None,
        "q_rate": _mean(q_rate_vals) if q_rate_vals else None,
        "k_rate": _mean(k_rate_vals) if k_rate_vals else None,
        "u_q_hat_rms": _mean(u_q_rms_vals) if u_q_rms_vals else None,
        "ep_tot_l2": ep_tot_mean,
        "ep_vres_l2": ep_vres_mean,
        "ep_qk_l2": ep_qk_mean,
        "ep_qk_over_vres": ep_qk_mean / ep_vres_mean if ep_vres_mean > 0 else float("nan"),
        "cos_ep_qk_vres": _mean(ep_cos_vals),
        "snr_ep_tot": _snr(ep_tot_vecs),
        "snr_ep_vres": _snr(ep_vres_vecs),
        "snr_ep_qk": _snr(ep_qk_vecs),
        "global_ce_l2": _mean(ce_l2_vals),
        "clip_factor": _mean(clip_vals),
        "cos_ce_fr": _mean(cos_ce_fr_vals),
        "group_ce_l2": {g: _mean(vs) for g, vs in grp_ce_norms.items()},
        "tail_grad": {
            "q_pos": _mean(tail_pos_q),
            "q_neg": _mean(tail_neg_q),
            "k_pos": _mean(tail_pos_k),
            "k_neg": _mean(tail_neg_k),
        }
        if qk_mode != "continuous"
        else None,
        "cos_meanv_ctx": cos_meanv_ctx_sum / max(cos_meanv_ctx_cnt, 1),
        "buckets": bucket_summary,
        "rms_ratio_1_to_32plus": (
            bucket_summary["1"]["ctx_rms_mean"] / max(bucket_summary["32+"]["ctx_rms_mean"], 1e-12)
        ),
        "synth_rms": synth_rms,
        "synth_l1": synth_l1,
        "synth_rms_ratio_1_to_64": synth_rms["1"] / max(synth_rms["64"], 1e-12),
        "synth_qk_grad_norm": synth_qk_grad_norm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PA0-v2 Step-0 gradient health & length-norm audit")
    parser.add_argument("--train-tsv", type=Path, default=Path("PolarEncoder/data/SST-2/train.tsv"))
    parser.add_argument("--out-dir", type=Path, default=Path("PolarAttention/results/pa0-v2-grad-check"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = parser.parse_args()

    t0 = time.monotonic()
    device = runner.configure_device(args.device)
    if device.type == "cuda":
        _ = torch.zeros(1, device=device)

    data = fitting_data(args.train_tsv)
    fit = data.train
    calib_ids = fit.tokens[:CALIB_ROWS]
    calib_mask = fit.mask[:CALIB_ROWS]

    per_arm: dict[str, list[dict]] = {spec[0]: [] for spec in ARM_SPECS}
    for seed in args.seeds:
        print(f"=== Seed {seed} ===", flush=True)
        base_state = _build_base_state(data.vocab_size, seed)
        batches = _sample_batches(fit, seed, NUM_BATCHES, BATCH_SIZE)
        for label, version, qk_mode, mapping in ARM_SPECS:
            res = _evaluate_arm_seed(
                label, version, qk_mode, mapping, data.vocab_size, base_state, calib_ids, calib_mask, batches, device
            )
            per_arm[label].append(res)
            print(
                f"  {label:22s} | QK/Vres={res['ep_qk_over_vres']:.3f} | "
                f"SNR(tot/V/QK)={res['snr_ep_tot']:.3f}/{res['snr_ep_vres']:.3f}/{res['snr_ep_qk']:.3f} | "
                f"RMS(1/32+)={res['rms_ratio_1_to_32plus']:.2f}x | "
                f"cos(mV,ctx)={res['cos_meanv_ctx']:+.3f} | clip={res['clip_factor']:.3f}",
                flush=True,
            )

    # Aggregate across seeds
    summary_arms = {}
    for label, records in per_arm.items():
        agg = {
            "label": label,
            "version": records[0]["version"],
            "qk_mode": records[0]["qk_mode"],
            "mapping": records[0]["mapping"],
            "n_seeds": len(records),
            "q_theta_mean": _mean([r["q_theta_mean"] for r in records]) if records[0]["q_theta_mean"] is not None else None,
            "q_window_mean": _mean([r["q_window_mean"] for r in records]) if records[0]["q_window_mean"] is not None else None,
            "q_rate": _mean([r["q_rate"] for r in records]) if records[0]["q_rate"] is not None else None,
            "k_rate": _mean([r["k_rate"] for r in records]) if records[0]["k_rate"] is not None else None,
            "u_q_hat_rms": _mean([r["u_q_hat_rms"] for r in records]) if records[0]["u_q_hat_rms"] is not None else None,
            "ep_tot_l2": _mean([r["ep_tot_l2"] for r in records]),
            "ep_vres_l2": _mean([r["ep_vres_l2"] for r in records]),
            "ep_qk_l2": _mean([r["ep_qk_l2"] for r in records]),
            "ep_qk_over_vres": _mean([r["ep_qk_over_vres"] for r in records]),
            "cos_ep_qk_vres": _mean([r["cos_ep_qk_vres"] for r in records]),
            "snr_ep_tot": _mean([r["snr_ep_tot"] for r in records]),
            "snr_ep_vres": _mean([r["snr_ep_vres"] for r in records]),
            "snr_ep_qk": _mean([r["snr_ep_qk"] for r in records]),
            "global_ce_l2": _mean([r["global_ce_l2"] for r in records]),
            "clip_factor": _mean([r["clip_factor"] for r in records]),
            "cos_ce_fr": _mean([r["cos_ce_fr"] for r in records]),
            "cos_meanv_ctx": _mean([r["cos_meanv_ctx"] for r in records]),
            "rms_ratio_1_to_32plus": _mean([r["rms_ratio_1_to_32plus"] for r in records]),
            "synth_rms_ratio_1_to_64": _mean([r["synth_rms_ratio_1_to_64"] for r in records]),
            "buckets": {
                bk: {
                    k: _mean([r["buckets"][bk][k] for r in records])
                    for k in ("l1_mean", "cancel_mean", "max_w_mean", "ctx_rms_mean")
                }
                for bk in ("1", "2-7", "8-31", "32+")
            },
            "synth_rms": {L: _mean([r["synth_rms"][L] for r in records]) for L in ("1", "4", "16", "64")},
            "synth_l1": {L: _mean([r["synth_l1"][L] for r in records]) for L in ("1", "4", "16", "64")},
            "synth_qk_grad_norm": {
                L: _mean([r["synth_qk_grad_norm"][L] for r in records]) for L in ("1", "4", "16", "64")
            },
            "group_ce_l2": {g: _mean([r["group_ce_l2"][g] for r in records]) for g in GROUP_NAMES},
            "tail_grad": {
                k: _mean([r["tail_grad"][k] for r in records]) for k in ("q_pos", "q_neg", "k_pos", "k_neg")
            }
            if records[0]["tail_grad"] is not None
            else None,
        }
        summary_arms[label] = agg

    payload = {
        "version": VERSION,
        "device": runner.device_record(device),
        "seeds": list(args.seeds),
        "n_batches": NUM_BATCHES,
        "batch_size": BATCH_SIZE,
        "calib_rows": CALIB_ROWS,
        "elapsed_seconds": time.monotonic() - t0,
        "arms": summary_arms,
        "per_seed": per_arm,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "summary.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary to {out_path} ({payload['elapsed_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
