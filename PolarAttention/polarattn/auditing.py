"""Training-side audits: aggregate only internal-validation counts from the selected model."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

_QUANTIZER_MOMENTS = frozenset({'theta', 'window'})
_ROW_ARRAYS = frozenset({'scores', 'weights', 'legal'})


def _merge_quantizer(acc: dict | None, fresh: dict | None) -> dict | None:
    if fresh is None:
        if acc is not None:
            raise ValueError('quantizer audit availability changed within a split')
        return None
    if acc is None:
        return {k: v.detach().cpu().clone() for k, v in fresh.items()}
    if acc.keys() != fresh.keys():
        raise ValueError('quantizer audit schema changed within a split')
    for k, v in fresh.items():
        if k in _QUANTIZER_MOMENTS:
            if not torch.equal(acc[k], v.cpu()):
                raise ValueError('physical threshold or window changed during evaluation')
        else:
            acc[k] += v.cpu()
    return acc


def _merge_counts(acc, fresh):
    if isinstance(fresh, dict):
        if acc is None:
            acc = {k: None for k in fresh}
        return {k: _merge_counts(acc[k], v) for k, v in fresh.items()}
    if fresh is None:
        if acc is not None:
            raise ValueError('attention audit schema changed within a split')
        return None
    value = fresh.detach().cpu()
    return value.clone() if acc is None else acc + value


def _plain(value):
    if isinstance(value, Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def _sum_buckets(buckets, metric):
    return torch.stack([x[metric] for x in buckets.values()]).sum(dim=0)


@torch.inference_mode()
def audit_best(job, data, record: dict, device: torch.device) -> dict:
    """Read only fitting-side material; validate the actual tensor-to-count relations."""
    with torch.random.fork_rng(devices=[]):
        model = job.model(data.vocab_size)
    model = model.to(device).eval()
    best = record['best']
    model.load_state_dict(best['model'])
    data = data.valid
    audit = dict.fromkeys(('embed', 'q', 'k', 'deep'))
    mixing = None
    correct, nll = 0, 0.0
    total = len(data.labels)
    for start in range(0, total, job.batch_size):
        end = start + job.batch_size
        ids, mask, labels = (value[start:end].to(device) for value in (data.tokens, data.mask, data.labels))
        logits, _, details = model(ids, mask, details=True)
        if not logits.isfinite().all().item():
            raise ValueError('nonfinite selected-model validation logits')
        correct += int((logits.argmax(-1) == labels).sum())
        nll += float(F.cross_entropy(logits, labels, reduction='sum'))
        attention = details['attention']
        grouped = {
            'embed': (details['embed'], details['embed_codes'], (1, 2, 3)),
            'deep': (details['deep'], details['deep_codes'], (1, 2, 3)),
            'q': (attention['q_stats'], attention['q'], (1, 3, 4)),
            'k': (attention['k_stats'], attention['k'], (1, 3, 4)),
        }
        for name, (stats, codes, dims) in grouped.items():
            if stats is not None and (not torch.equal(stats['event'], (codes != 0).sum(dim=dims))
                                      or not (stats['denominator'] == mask.sum() * codes.shape[-1]).all().item()):
                raise ValueError(f'{name}: event counts or denominator disagree with actual codes')
            audit[name] = _merge_quantizer(audit[name], stats)
        mixing = _merge_counts(mixing, {k: v for k, v in attention['mixing'].items() if k not in _ROW_ARRAYS})

    if total != best['n'] or correct != best['correct'] or abs(nll / total - best['nll']) > 1e-6:
        raise ValueError('diagnostic pass does not reproduce the selected validation record')
    if (not torch.equal(mixing['legal_pairs'], mixing['score_pos'] + mixing['score_neg'] + mixing['score_zero'])
            or not torch.equal(mixing['valid_rows'], _sum_buckets(mixing['buckets'], 'rows'))
            or not torch.equal(mixing['zero_score_rows'], _sum_buckets(mixing['buckets'], 'zero_score_rows'))):
        raise ValueError('masked row or pair counts do not reconcile')
    if job.qk_mode == 'signed' and not torch.equal(mixing['coactive_products'], mixing['same_products'] + mixing['opposite_products']):
        raise ValueError('signed coactivity counts do not reconcile')
    return _plain({'n': total, 'correct': correct, 'best_epoch': best['epoch'], 'quantizers': audit, 'mixing': mixing})
