"""Seed-paired, pointwise descriptive summaries of D1-A and D1-B endpoints."""

from __future__ import annotations

from math import fsum, isfinite, sqrt
from statistics import mean, stdev

from .formal_state import require

SEEDS = tuple(range(10))
BASES = ('pow2_l1', 'max_gap2', 'softmax')
T95 = 2.2621571628540993
PP, XP, PX, XX = (f'a/{key}' for key in ('mass_p_shape_p', 'mass_x_shape_p', 'mass_p_shape_x', 'mass_x_shape_x'))
NATIVE = 'b/original'

A_TERMS = {
    'mass_change_at_p_shape': {XP: 1., PP: -1.},
    'shape_change_at_p_mass': {PX: 1., PP: -1.},
    'mass_change_at_x_shape': {XX: 1., PX: -1.},
    'shape_change_at_x_mass': {XX: 1., XP: -1.},
    'mass_factor': {XP: .5, PP: -.5, XX: .5, PX: -.5},
    'shape_factor': {PX: .5, PP: -.5, XX: .5, XP: -.5},
    'mass_by_shape_interaction': {XX: 1., PX: -1., XP: -1., PP: 1.},
    'shape_and_mass_joint_switch': {XX: 1., PP: -1.},
    'remove_p_coefficient_sign': {'a/abs_p': 1., PP: -1.},
    'exact_l1_minus_p_round_up': {'a/exact_l1': 1., PP: -1.},
}
B_TERMS = {
    'fold_both_minus_native': {'b/fold_both': 1., NATIVE: -1.},
    'fold_q_minus_native': {'b/fold_q': 1., NATIVE: -1.},
    'fold_k_minus_native': {'b/fold_k': 1., NATIVE: -1.},
    'permute_k_mean_minus_native': {**{f'b/permute_k_{i}': .25 for i in range(4)}, NATIVE: -1.},
}


def _estimate(values):
    present = [v for v in values if v is not None]
    if len(present) != len(SEEDS):
        return {'n_seeds': len(present), 'per_seed': values, 'mean': None, 'sample_sd': None,
                'ci95': None, 'positive_seeds': None, 'negative_seeds': None}
    m, sd = mean(present), stdev(present)
    radius = T95 * sd / sqrt(len(SEEDS))
    return {'n_seeds': len(SEEDS), 'per_seed': values, 'mean': m, 'sample_sd': sd, 'ci95': [m - radius, m + radius],
            'positive_seeds': sum(v > 0. for v in present), 'negative_seeds': sum(v < 0. for v in present)}


def _table(sources, terms):
    keys = sorted(set.intersection(*(set(s['branches'][name]) for s in sources for name in terms)))
    result = {}
    for key in keys:
        values = []
        for source in sources:
            comps = [source['branches'][name][key] for name in terms]
            values.append(None if any(v is None for v in comps) else fsum(w*v for w, v in zip(terms.values(), comps, strict=True)))
        result[key] = _estimate(values)
    return result


def summarize(sources):
    require(isinstance(sources, list) and len(sources) == 30, 'D1 requires exactly 30 signed checkpoints')
    idx = {}
    for s in sources:
        key = s['seed'], s['base']
        require(type(s['seed']) is int and s['seed'] in SEEDS and s['base'] in BASES and key not in idx,
                'unknown or duplicate D1 source')
        require(s['branches'] and all(all(v is None or type(v) in (float, int) and isfinite(v) for v in m.values())
                                      for m in s['branches'].values()), 'D1 endpoints must be finite or null')
        idx[key] = s
    by_base = {}
    for base in BASES:
        good = [idx[seed, base] for seed in SEEDS]
        branches = list(good[0]['branches'])
        require(all(set(s['branches']) == set(branches) for s in good), 'source variants differ within a trained mapping')
        a_terms = A_TERMS.copy()
        if base != 'softmax':
            a_terms['zero_row_only_switch'] = {'a/zero_toggle': 1., NATIVE: -1.}
        by_base[base] = {
            'branch_levels_and_vs_native': {name: _table(good, {name: 1.}) for name in sorted(branches)},
            'd1_a': {name: {'terms': block, 'estimates': _table(good, block)} for name, block in a_terms.items()},
            'd1_b': {name: {'terms': block, 'estimates': _table(good, block)} for name, block in B_TERMS.items()},
        }
    return {'confidence': .95, 'interval_type': 'pointwise descriptive paired t over ten source checkpoints (not PA2 inference)',
            'seeds': list(SEEDS), 'bases': by_base}
