"""PA-F paired diagnostics from saved binary margins and integer correct counts."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import groupby
from math import exp, fsum, isfinite, log1p, sqrt

SEEDS = tuple(range(10))
ARMS = ('signed', 'folded')
T95 = Fraction('2.2621571628540993')
DELTA_PP = Fraction(1, 2)


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def predictions(labels, margins):
    """Measure a fixed panel using exact tie-aware ranking and stable logistic NLL."""
    n = len(labels)
    _require(n > 0 and len(margins) == n and all(type(y) is int and y in (0, 1) for y in labels), 'bad binary panel')
    _require(all(type(z) is float and isfinite(z) for z in margins), 'nonfinite or malformed score margin')
    confusion = [[0, 0], [0, 0]]
    loss, p_sq = [], []
    for y, z in zip(labels, margins, strict=True):
        confusion[y][z > 0.] += 1
        s = exp(-abs(z))
        loss.append(log1p(s) + (max(0., -z) if y else max(0., z)))
        p = (1. if z >= 0. else s) / (1. + s)
        p_sq.append((p - y)**2)
    class_counts = [sum(row) for row in confusion]
    _require(min(class_counts) > 0, 'both labels required for PA-F')
    twice_rank_positive, seen = 0, 0
    for _, group in groupby(sorted(zip(margins, labels)), key=lambda entry: entry[0]):
        scored = [y for _, y in group]
        twice_rank_positive += sum(scored) * (2 * seen + len(scored) + 1)
        seen += len(scored)
    p = class_counts[1]
    roc_num, roc_den = twice_rank_positive - p*(p + 1), 2 * p * class_counts[0]
    correct = confusion[0][0] + confusion[1][1]
    return {'n': n, 'correct': correct, 'accuracy': correct / n, 'nll': fsum(loss) / n,
            'brier': fsum(p_sq) / n, 'auroc': roc_num / roc_den, 'auroc_numerator': roc_num,
            'auroc_denominator': roc_den, 'confusion': confusion,
            'class_counts': class_counts, 'class_recall': [confusion[k][k] / class_counts[k] for k in (0, 1)],
            'positive_rate': (confusion[0][1] + confusion[1][1]) / n}


def compare(labels, signed, folded):
    arms = {'signed': predictions(labels, signed), 'folded': predictions(labels, folded)}
    table = Counter((int(s > 0.) == y, int(m > 0.) == y) for y, s, m in zip(labels, signed, folded, strict=True))
    right_left = table[False, True]
    left_right = table[True, False]
    _require(arms['signed']['correct'] - arms['folded']['correct'] == left_right - right_left, 'paired counts disagree')
    return {'arms': arms, 'paired': {'both_correct': table[True, True], 'both_wrong': table[False, False],
                                    'signed_only': left_right, 'folded_only': right_left,
                                    'prediction_flips': left_right + right_left}}


def _accuracy_contrast(diff_counts, n_rows):
    values = [Fraction(100 * k, n_rows) for k in diff_counts]
    center = sum(values) / len(values)
    variance = sum((v - center)**2 for v in values) / (len(values) - 1)
    radius_squared = T95**2 * variance / len(values)
    radius = sqrt(radius_squared)
    if center > DELTA_PP and (center - DELTA_PP)**2 > radius_squared:
        decision = 'signed_practical_advantage'
    elif center < -DELTA_PP and (-DELTA_PP - center)**2 > radius_squared:
        decision = 'folded_practical_advantage'
    elif abs(center) < DELTA_PP and (DELTA_PP - abs(center))**2 > radius_squared:
        decision = 'approximately_equivalent'
    else:
        decision = 'undetermined'
    return {'mean_pp': float(center), 'sample_sd_pp': sqrt(variance),
            'ci95_pp': [float(center) - radius, float(center) + radius], 'delta_pp': float(DELTA_PP),
            'verdict': decision, 'folded_not_materially_worse': center < DELTA_PP and (DELTA_PP - center)**2 > radius_squared}


def summarize(rows, *, n, majority_correct):
    _require(len(rows) == len(SEEDS) and sorted(x['seed'] for x in rows) == list(SEEDS), 'expected ten paired sources')
    seeds = sorted(rows, key=lambda r: r['seed'])
    paired, differences, old, new_fold_minus_old_fold, old_gap_attenuation = [], [], [], [], []
    for result in seeds:
        best = result['internal']['arms']
        s, m = (best[arm]['correct'] for arm in ARMS)
        _require(all(v['n'] == n and type(v['correct']) is int and 0 <= v['correct'] <= n for v in best.values()), 'bad internal correct counts')
        baseline = result['old_readout_d1']
        ds, dm = baseline['signed_correct'], baseline['folded_correct']
        _require(all(type(x) is int and 0 <= x <= n for x in (ds, dm)), 'bad D1 counts')
        gap = s - m
        ps = result['internal']['paired']
        _require(gap == ps['signed_only'] - ps['folded_only'], 'non-reproducing probe pairing')
        paired.append({'seed': result['seed'], 'signed_correct': s, 'folded_correct': m, 'n': n, 'difference_pp': 100 * gap / n,
                       'signed_only': ps['signed_only'], 'folded_only': ps['folded_only']})
        differences.append(gap)
        old.append(ds - dm)
        new_fold_minus_old_fold.append(m - dm)
        old_gap_attenuation.append((ds - dm) - gap)
    new = _accuracy_contrast(differences, n)
    gate = all(Fraction(x[a], n) > Fraction(majority_correct, n) + Fraction(1, 20)
               for x in paired for a in ('signed_correct', 'folded_correct'))
    return {'n': n, 'n_seeds': len(SEEDS), 'df': 9, 'confidence': .95, 'majority_correct': majority_correct,
            'readability_gate': {'rule': 'both probes in every seed strictly exceed internal majority by 5 pp', 'passed': gate},
            'primary_signed_minus_folded': {**new, 'per_seed': paired},
            'd1_reference_descriptive': {'old_signed_minus_old_folded': _accuracy_contrast(old, n)['mean_pp'],
                                         'new_folded_minus_old_folded': _accuracy_contrast(new_fold_minus_old_fold, n)['mean_pp'],
                                         'old_gap_minus_new_gap': _accuracy_contrast(old_gap_attenuation, n)['mean_pp'],
                                         'same_source_different_readout_capacity': True}}
