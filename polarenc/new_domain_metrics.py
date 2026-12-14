"""Fixed-checkpoint binary sentiment diagnostics from aligned labels and raw margins."""

from collections.abc import Mapping
from operator import itemgetter
from statistics import mean

import numpy as np

from .yelp_metrics import metrics, paired_contrast
from .yelp_threshold_diagnostic import ARMS, FPR, roc_counts

SEEDS = tuple(range(10))
MISS_RADII = (0.5, 1.0, 2.0)
_RATE_METRICS = ('accuracy', 'balanced_accuracy', 'tpr', 'tnr', 'fpr', 'positive_rate', 'roc_auc')
_COUNT_METRICS = ('tp', 'tn', 'fp', 'fn', 'correct', 'predicted_positive')
_SCALE = {'pp': 100.0, 'count': 1.0, 'nats': 1.0}


def _model_row(margins, labels, positive):
    scores = np.asarray(margins)
    base = metrics(scores, labels)
    fp_curve, tp_curve = roc_counts(scores, positive)
    n_neg, n_pos = int(fp_curve[-1]), int(tp_curve[-1])
    tn, tp = (base['correct_by_label'][label] for label in ('0', '1'))
    fp, fn = n_neg - tn, n_pos - tp
    tpr, tnr = tp / n_pos, tn / n_neg
    # Use the same tied-score, linear empirical ROC diagnostic as the prior domains.
    # At an exact FPR with a vertical segment, np.interp returns its upper endpoint.
    tpr_at_fpr = np.interp(FPR, fp_curve / n_neg, tp_curve / n_pos).tolist()
    failures = scores[positive & (scores <= 0)]
    misses = {}
    for radius in MISS_RADII:
        far = int(np.count_nonzero(failures < -radius))
        near = fn - far
        misses[str(radius)] = dict(n_positive=n_pos, near_count=near, far_count=far,
                                   near_rate=near / n_pos, far_rate=far / n_pos)
    return dict(accuracy=base['accuracy'], balanced_accuracy=(tpr + tnr) / 2,
                tpr=tpr, tnr=tnr, fpr=fp / n_neg, positive_rate=base['predicted_positive'] / base['n'],
                roc_auc=base['roc_auc'], nll=base['nll'],
                counts=dict(tp=tp, tn=tn, fp=fp, fn=fn, correct=base['correct'],
                            predicted_positive=base['predicted_positive']),
                tpr_at_fpr=tpr_at_fpr, positive_misses=misses)


def _entry(rows, get, unit):
    levels = {arm: [get(row[arm]) for row in rows] for arm in ARMS}
    gaps = [sb - mb for sb, mb in zip(levels['SB'], levels['MB'], strict=True)]
    contrast = paired_contrast(gaps, scale=_SCALE[unit])
    return {**{arm: mean(values) for arm, values in levels.items()},
            f'SB_minus_MB_{unit}': contrast}


def summarize_domain(labels, margins_by_seed):
    """Summarize one fixed panel with both binary classes in its original order.

    ``margins_by_seed`` maps the original seeds 0 through 9 (integer or JSON
    string keys) to exactly ``{'MB': margins, 'SB': margins}``. Every margin
    vector aligns positionally with ``labels`` (0 negative, 1 positive). This
    function does not read artifacts or check model/sample provenance.

    ``rows`` are in seed order; counts use the original rule margin > 0. Each
    ``positive_misses[str(radius)]`` splits false negatives into [-radius, 0]
    and margin < -radius. The common denominator (``n_positive``) counts
    all examples labeled positive, not just the missed examples. The five
    ``tpr_at_fpr`` entries follow ``matched_fpr`` and never select a cutoff.

    Summary arm levels are unrounded ten-seed means in their original units
    (rates in [0, 1], NLL in nats, counts in examples). ``SB_minus_MB_*``
    gives same-seed pointwise 95% t intervals in pp, nats or example counts.
    """
    if not isinstance(margins_by_seed, Mapping):
        raise ValueError('Expected a mapping with the ten seeds 0 through 9')
    pairs = {str(seed): pair for seed, pair in margins_by_seed.items()}
    if len(margins_by_seed) != len(SEEDS) or set(pairs) != set(map(str, SEEDS)):
        raise ValueError('Expected exactly the ten seeds 0 through 9')
    labels = np.asarray(labels)
    positive = labels == 1
    rows = []
    for seed in SEEDS:
        pair = pairs[str(seed)]
        if not isinstance(pair, Mapping) or set(pair) != set(ARMS):
            raise ValueError(f'Seed {seed} requires exactly the MB and SB arms')
        row = dict(seed=seed)
        for arm in ARMS:
            try:
                row[arm] = _model_row(pair[arm], labels, positive)
            except ValueError as exc:
                raise ValueError(f'Seed {seed} {arm}: {exc}') from exc
        rows.append(row)

    n_pos = int(np.count_nonzero(positive))
    default_and_auc = {name: _entry(rows, itemgetter(name), 'pp') for name in _RATE_METRICS}
    default_and_auc['nll'] = _entry(rows, itemgetter('nll'), 'nats')
    counts = {name: _entry(rows, lambda arm: arm['counts'][name], 'count') for name in _COUNT_METRICS}
    tpr_at_matched_fpr = [dict(fpr=fpr, **_entry(rows, lambda arm: arm['tpr_at_fpr'][i], 'pp'))
                          for i, fpr in enumerate(FPR)]
    positive_misses = {}
    for radius in map(str, MISS_RADII):
        positive_misses[radius] = {'n_positive': n_pos}
        for name, unit in (('near_count', 'count'), ('far_count', 'count'),
                           ('near_rate', 'pp'), ('far_rate', 'pp')):
            positive_misses[radius][name] = _entry(rows, lambda arm: arm['positive_misses'][radius][name], unit)
    return dict(n=int(labels.size), label_counts={'0': int(labels.size) - n_pos, '1': n_pos},
                matched_fpr=list(FPR), rows=rows, default_and_auc=default_and_auc, counts=counts,
                tpr_at_matched_fpr=tpr_at_matched_fpr, positive_misses=positive_misses)


def paired_gap_change(target_rows, source_rows, get, *, scale=100.0, source_get=None):
    """Summarize (SB - MB) target minus (SB - MB) source for matching seeds.

    Each input must contain rows ``{'seed': seed, 'MB': ..., 'SB': ...}`` in
    exact seed order 0 through 9 (no pairing by metric rank). ``get`` is a key
    or callable selecting a raw scalar from an arm. ``source_get`` defaults to
    ``get``; use it for old SST-2 keys such as ``'tpr0'`` vs ``'tpr'`` or
    ``'auc'`` vs ``'roc_auc'``. Pass scale=1 for nats; the default is pp for
    fractions. The caller verifies provenance and comparable metric definitions.
    """
    target_get = itemgetter(get) if isinstance(get, str) else get
    if source_get is None:
        source_get = target_get
    elif isinstance(source_get, str):
        source_get = itemgetter(source_get)

    def gap(rows, selector):
        rows = tuple(rows)
        if tuple(row['seed'] for row in rows) != SEEDS:
            raise ValueError('Both domains require the ten original seeds in seed order')
        return [float(selector(row['SB'])) - float(selector(row['MB'])) for row in rows]

    target, source = gap(target_rows, target_get), gap(source_rows, source_get)
    return paired_contrast([a - b for a, b in zip(target, source, strict=True)], scale=scale)
