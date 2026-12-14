"""Preregistered ten-seed PE9 interaction; consumes counts only, never opens scores or labels."""
from __future__ import annotations

from collections.abc import Mapping
import math
from statistics import mean, stdev

ARMS = ('FS', 'FA', 'US', 'UA')
SEEDS = tuple(range(10))
PRACTICAL_PP = .5


def _critical_t9(cdf):
    # t = sqrt(9) tan(x) transforms the density into a multiple of cos(x)^8.
    def int_cos8(x):
        term = x
        for power in (2, 4, 6, 8):
            term = (math.sin(x) * math.cos(x) ** (power - 1) + (power - 1) * term) / power
        return term

    norm = int_cos8(math.pi / 2)
    lo, hi = 0., math.pi / 2
    for _ in range(58):
        mid = (lo + hi) / 2
        if .5 + .5 * int_cos8(mid) / norm < cdf:
            lo = mid
        else:
            hi = mid
    return 3 * math.tan((lo + hi) / 2)


T_PRIMARY = _critical_t9(.975)
T_AUXILIARY = _critical_t9(1 - .05 / 8)  # Bonferroni family of four two-sided support intervals.


def _summary(values, critical, level):
    average, deviation = mean(values), stdev(values)
    half = critical * deviation / math.sqrt(len(values))
    return dict(mean_pp=average, sd_pp=deviation, level=level,
                interval_pp=[average - half, average + half], by_seed_pp=values,
                positive=sum(v > 0 for v in values), negative=sum(v < 0 for v in values))


def _primary_status(interval):
    lo, hi = interval
    if lo > PRACTICAL_PP:
        return 'practical_positive_interaction'
    if hi < -PRACTICAL_PP:
        return 'practical_reverse_interaction'
    if -PRACTICAL_PP < lo and hi < PRACTICAL_PP:
        return 'no_practical_interaction_in_this_setting'
    return 'undetermined'


def analyze_correct_counts(correct_by_seed, *, n, controlled_exposure, readable_baseline):
    """Summarize correct counts evaluated on a shared, fixed panel; no score access.

    The caller verifies panel identity and per-arm predictions. ``correct_by_seed``
    maps integer seeds 0 through 9 to FS/FA/US/UA original correct counts.
    Both gates are precomputed binary decisions, not thresholds estimated here.
    """
    if (type(n) is not int or n <= 0 or type(controlled_exposure) is not bool or type(readable_baseline) is not bool
            or not isinstance(correct_by_seed, Mapping) or set(correct_by_seed) != set(SEEDS)
            or any(type(seed) is not int for seed in correct_by_seed)):
        raise ValueError('Expected a common integer denominator, ten paired seed IDs and two audited gates')
    rows = []
    for seed in SEEDS:
        arms = correct_by_seed[seed]
        if (not isinstance(arms, Mapping) or set(arms) != set(ARMS)
                or any(type(c) is not int or not 0 <= c <= n for c in arms.values())):
            raise ValueError(f'Invalid PE9 four-arm counts for seed {seed}')
        rows.append({a: arms[a] for a in ARMS})

    def contrast(weights, critical, level):
        return _summary([100 * sum(r[k] * w for k, w in weights.items()) / n for r in rows], critical, level)

    interaction = contrast(dict(FS=1, FA=-1, US=-1, UA=1), T_PRIMARY, .95)
    support = {label: contrast(weights, T_AUXILIARY, .9875) for label, weights in (
        ('frozen_gap', dict(FS=1, FA=-1)), ('unfrozen_gap', dict(US=1, UA=-1)),
        ('retained_gain', dict(US=1, FS=-1)), ('folded_gain', dict(UA=1, FA=-1)))}
    primary = _primary_status(interaction['interval_pp'])
    d = PRACTICAL_PP
    if not controlled_exposure or not readable_baseline:
        verdict = 'practical_compensation_not_interpretable_without_gates'
    elif (primary != 'practical_positive_interaction' or support['frozen_gap']['interval_pp'][0] <= d
          or support['folded_gain']['interval_pp'][0] <= d or support['retained_gain']['interval_pp'][0] <= -d):
        verdict = 'folded_compensation_not_established'
    else:
        lo, hi = support['unfrozen_gap']['interval_pp']
        if lo > d:
            verdict = 'partial_compensation_with_practical_remaining_gap'
        elif hi < -d:
            verdict = 'folded_overtakes_retained'
        elif -d < lo and hi < d:
            verdict = 'compensation_to_practical_equivalence_in_this_setting'
        else:
            verdict = 'folded_improvement_established_remaining_gap_undetermined'
    return dict(n=n, seed_order=list(SEEDS), practical_margin_pp=d,
                arm_values={a: dict(correct=[r[a] for r in rows], mean_accuracy_percent=100 * mean(r[a] for r in rows) / n)
                            for a in ARMS},
                interaction=interaction, support=support, primary_status=primary, compensation_status=verdict,
                gates=dict(controlled_exposure=controlled_exposure, readable_baseline=readable_baseline))
