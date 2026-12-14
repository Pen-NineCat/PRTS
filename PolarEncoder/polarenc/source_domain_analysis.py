"""PE8F preregistered seed-paired positive-class recall contrasts from counts only."""
from collections.abc import Mapping
from statistics import mean, stdev
import math

from .adaptive_probe_analysis import T_PRIMARY, T_AUXILIARY

CELLS = ('sst2/MB','sst2/SB','amazon/MB','amazon/SB')
SEEDS = tuple(range(10))
DELTA = 2.0


def _interval(values, critical, level):
    m, sd = mean(values), stdev(values)
    h = critical * sd / math.sqrt(len(values))
    return dict(mean_pp=m, sd_pp=sd, interval_pp=[m-h,m+h], confidence=level, by_seed_pp=values,
                positive_seeds=sum(x>0 for x in values), negative_seeds=sum(x<0 for x in values))


def analyze_positive_counts(by_seed, *, n_positive, matched_exposure, readable):
    """The caller supplies verified true-positive counts from the common locked panel."""
    if (type(n_positive) is not int or n_positive <= 0 or type(matched_exposure) is not bool or type(readable) is not bool
            or not isinstance(by_seed, Mapping) or set(by_seed) != set(SEEDS) or any(type(s) is not int for s in by_seed)):
        raise ValueError('Expected a common positive denominator and ten paired integer seeds')
    rows=[]
    for seed in SEEDS:
        row=by_seed[seed]
        if (not isinstance(row, Mapping) or set(row)!=set(CELLS)
                or any(type(x) is not int or not 0<=x<=n_positive for x in row.values())):
            raise ValueError(f'Expected four valid true-positive counts for seed {seed}')
        rows.append([row[k] for k in CELLS])
    def contrast(weights, main=False):
        x=[100*sum(a*b for a,b in zip(row,weights,strict=True))/n_positive for row in rows]
        return _interval(x,T_PRIMARY if main else T_AUXILIARY,.95 if main else .9875)
    levels={key:dict(true_positive=[r[i] for r in rows],mean_tpr_percent=100*mean(r[i] for r in rows)/n_positive)
            for i,key in enumerate(CELLS)}
    primary=contrast((1,-1,-1,1), main=True)
    support=dict(sst2_gap=contrast((-1,1,0,0)),amazon_gap=contrast((0,0,-1,1)),
                 mb_source_change=contrast((-1,0,1,0)),sb_source_change=contrast((0,-1,0,1)))
    lo,hi=primary['interval_pp']
    status=('practical_shrinkage' if hi < -DELTA else 'practical_increase' if lo > DELTA else
            'no_practical_interaction_here' if -DELTA < lo and hi < DELTA else 'undetermined')
    mb_improved=(status=='practical_shrinkage' and support['sst2_gap']['interval_pp'][0]>DELTA
                 and support['mb_source_change']['interval_pp'][0]>DELTA
                 and support['sb_source_change']['interval_pp'][0]>-DELTA)
    return dict(n_positive=n_positive,seed_order=list(SEEDS), arm_values=levels, primary=primary,support=support,
                interaction_status=status, matched_exposure=matched_exposure,readable=readable,
                practical_margin_pp=DELTA, mb_improvement_with_control=mb_improved and matched_exposure and readable)
