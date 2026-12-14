"""Read-only, independent audit of PA2 scoring records already loaded by the caller.

This module neither imports the scorer/statistics implementation nor performs
I/O. The caller owns authorization, provenance, published row order, and the
exposure audit. The only inferential decisions here are on the full panel.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import exp, fsum, isclose, isfinite, log1p, sqrt


# Repeat the frozen matrix and primary contrasts here rather than importing
# executable scoring or training code into the independent review path.
_SEEDS = tuple(str(seed) for seed in range(10))
_ARMS = (
    'signed-pow2_l1', 'signed-max_gap2', 'signed-softmax',
    'magnitude-pow2_l1', 'magnitude-max_gap2', 'magnitude-softmax',
    'binary-pow2_l1', 'binary-max_gap2', 'continuous-softmax',
)
_PRIMARY = {
    'qk_sign': ('signed-pow2_l1', 'magnitude-pow2_l1'),
    'signed_mapping': ('signed-max_gap2', 'signed-pow2_l1'),
}
_OPTIONAL_METRICS = {'class_counts', 'class_correct', 'positive'}
_T_DESCRIPTIVE = Fraction('2.2621571628540993')
_ANCHOR = 'continuous-softmax'


def _auxiliary_terms():
    terms = {}
    for mapping in ('pow2_l1', 'max_gap2'):
        for code in ('signed', 'magnitude'):
            terms[f'{code}_minus_binary_{mapping}'] = {f'{code}-{mapping}': 1, f'binary-{mapping}': -1}
    for code, mappings in (('signed', ('pow2_l1', 'max_gap2', 'softmax')),
                           ('magnitude', ('pow2_l1', 'max_gap2', 'softmax')),
                           ('binary', ('pow2_l1', 'max_gap2'))):
        for earlier, later in combinations(mappings, 2):
            terms[f'{code}_{later}_minus_{earlier}'] = {f'{code}-{later}': 1, f'{code}-{earlier}': -1}
    terms['mapping_by_polarity'] = {
        'signed-max_gap2': 1, 'magnitude-max_gap2': -1, 'signed-pow2_l1': -1, 'magnitude-pow2_l1': 1,
    }
    terms['signed_minus_magnitude_softmax'] = {'signed-softmax': 1, 'magnitude-softmax': -1}
    return terms


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _mapping(value, where, keys=None):
    _require(isinstance(value, dict), f'{where}: expected a dictionary')
    if keys is not None:
        _require(value.keys() == set(keys), f'{where}: unexpected or missing keys')
    return value


def _array(value, where, length=None):
    _require(isinstance(value, list) and (length is None or len(value) == length),
             f'{where}: unexpected list type or length')
    return value


def _finite(value, where):
    if type(value) in (int, float):
        try:
            if isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f'{where}: expected a finite number')


def _compare(actual, expected, where):
    """Check all independently derived fields; permit unrelated extra metadata."""
    if isinstance(expected, dict):
        actual = _mapping(actual, where)
        for key, value in expected.items():
            _require(key in actual, f'{where}.{key}: missing field')
            _compare(actual[key], value, f'{where}.{key}')
    elif isinstance(expected, list):
        for i, value in enumerate(_array(actual, where, len(expected))):
            _compare(value, expected[i], f'{where}[{i}]')
    elif type(expected) is float:
        actual = _finite(actual, where)
        _require(isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
                 f'{where}: reported {actual!r}, recomputed {expected!r}')
    else:
        _require(type(actual) is type(expected) and actual == expected,
                 f'{where}: reported {actual!r}, recomputed {expected!r}')


def _panel_rows(panel):
    """Index the common panel by ID; retain overlap independently of unit rows."""
    index = {}
    keep = []
    for i, row in enumerate(_array(_mapping(panel, 'panel').get('rows'), 'panel.rows')):
        where = f'panel.rows[{i}]'
        row_id, label, overlap = _array(row, where, 3)
        _require(type(row_id) is int and row_id not in index, f'{where}: invalid or repeated row ID')
        _require(type(label) is int and label in (0, 1), f'{where}: expected a binary integer label')
        _require(type(overlap) is bool, f'{where}: expected a boolean overlap flag')
        index[row_id] = (i, label)
        if not overlap:
            keep.append(i)
    _require(index, 'panel.rows: full panel must not be empty')
    return index, keep


def _unit_rows(raw, panel, where):
    ordered = [None] * len(panel)
    for i, row in enumerate(_array(raw, where, len(panel))):
        location = f'{where}[{i}]'
        row_id, label, logit0, logit1, pred = _array(row, location, 5)
        _require(type(row_id) is int and row_id in panel, f'{location}: row is not in the panel')
        slot, expected_label = panel[row_id]
        _require(ordered[slot] is None, f'{location}: repeated row ID {row_id}')
        _require(type(label) is int and label == expected_label, f'{location}: label differs from panel')
        margin = _finite(logit1, f'{location}.logit1') - _finite(logit0, f'{location}.logit0')
        _require(isfinite(margin), f'{location}: nonfinite binary64 score margin')
        _require(type(pred) is int and pred == int(margin > 0), f'{location}: prediction differs from logits')
        ordered[slot] = label, margin, pred
    return ordered


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _auc(groups, n0, n1):
    # Sweep each distinct margin once. Trapezoid area in integer count units
    # credits each positive/negative tie one half, without enumerating pairs.
    negatives_below = twice_area = 0
    for margin in sorted(groups):
        negatives, positives = groups[margin]
        twice_area += positives * (2 * negatives_below + negatives)
        negatives_below += negatives
    return _ratio(twice_area, 2 * n0 * n1)


def _metrics(rows):
    # A confusion matrix provides an independent calculation of all counts.
    matrix = [[0, 0], [0, 0]]
    groups = {}
    losses = []
    correct_mask = []
    for label, margin, pred in rows:
        matrix[label][pred] += 1
        correct_mask.append(label == pred)
        groups.setdefault(margin, [0, 0])[label] += 1
        # Stable two-class softplus: no cancellation of large absolute logits
        # and no log of a rounded probability.
        wrong_margin = -margin if label else margin
        losses.append(max(0.0, wrong_margin) + log1p(exp(-abs(wrong_margin))))

    n = len(rows)
    class_counts = [sum(label_row) for label_row in matrix]
    class_correct = [matrix[0][0], matrix[1][1]]
    correct = sum(class_correct)
    positive = matrix[0][1] + matrix[1][1]
    return {
        'n': n, 'correct': correct, 'accuracy': _ratio(correct, n),
        'nll': fsum(loss / n for loss in losses) if n else None,
        'auroc': _auc(groups, *class_counts),
        'class_recall': [_ratio(c, total) for c, total in zip(class_correct, class_counts, strict=True)],
        'positive_rate': _ratio(positive, n),
        'class_counts': class_counts, 'class_correct': class_correct, 'positive': positive,
    }, correct_mask


def _check_metrics(claim, computed, where):
    claim = _mapping(claim, where)
    checked = {key: value for key, value in computed.items() if key not in _OPTIONAL_METRICS or key in claim}
    _compare(claim, checked, where)


def _interval(differences, n_rows, t_critical):
    seed_n = len(differences)
    pp = Fraction(100, n_rows)
    mean = pp * Fraction(sum(differences), seed_n)
    # Sum of all unordered pairwise squared differences = k times the
    # centered sum of squares. k is ten here, never the number of panel rows.
    squared_gaps = sum((a - b)**2 for a, b in combinations(differences, 2))
    variance = pp**2 * Fraction(squared_gaps, seed_n * (seed_n - 1))
    width_squared = t_critical**2 * variance / seed_n
    width = sqrt(width_squared)
    description = {'mean_pp': float(mean), 'sample_sd_pp': sqrt(variance),
                   'ci_pp': [float(mean) - width, float(mean) + width]}
    return description, mean, width_squared


def _verdict(mean, width_squared, delta):
    # Compare the unsigned distance to the relevant bound with the interval
    # half-width squared. Never classify based on rounded CI endpoints.
    def exceeds_width(distance):
        return distance > 0 and distance * distance > width_squared

    if exceeds_width(mean - delta):
        return 'practical_advantage'
    if exceeds_width(-delta - mean):
        return 'reverse_advantage'
    if exceeds_width(delta - abs(mean)):
        return 'approximately_equivalent'
    return 'undetermined'


def _primary(counts, masks, n_rows, t_critical, delta, *, inferential):
    results = {}
    for contrast, (left, right) in _PRIMARY.items():
        per_seed = {}
        differences = []
        for seed in _SEEDS:
            # Start at the paired row level (discordant correctness only),
            # and separately check that the difference agrees with the totals.
            paired = Counter(zip(masks[seed][left], masks[seed][right], strict=True))
            diff = paired[True, False] - paired[False, True]
            lhs, rhs = counts[seed][left]['correct'], counts[seed][right]['correct']
            _require(diff == lhs - rhs, f'{contrast}, seed {seed}: paired rows disagree with counts')
            per_seed[seed] = {'left': {'correct': lhs, 'n': n_rows}, 'right': {'correct': rhs, 'n': n_rows},
                              'difference_pp': 100 * diff / n_rows}
            differences.append(diff)
        desc, center, width_squared = _interval(differences, n_rows, t_critical)
        results[contrast] = {'left_cell': left, 'right_cell': right, 'per_seed': per_seed, **desc}
        if inferential:
            results[contrast]['verdict'] = _verdict(center, width_squared, delta)
    return results


def _check_auxiliary(claim, counts, n_rows, where):
    _compare(claim, {'confidence': .95, 'df': len(_SEEDS) - 1}, where)
    _require(_finite(claim.get('t_critical'), f'{where}.t_critical') == float(_T_DESCRIPTIVE),
             f'{where}.t_critical: disagrees with registered descriptive t critical')
    expected_terms = _auxiliary_terms()
    comparisons = _mapping(claim.get('comparisons'), f'{where}.comparisons', expected_terms)
    for name, terms in expected_terms.items():
        location = f'{where}.comparisons.{name}'
        comparison = _mapping(comparisons[name], location)
        _mapping(comparison.get('terms'), f'{location}.terms', terms)
        per_seed = _mapping(comparison.get('per_seed'), f'{location}.per_seed', _SEEDS)
        differences = []
        for seed, cell_claim in per_seed.items():
            seed_location = f'{location}.per_seed.{seed}'
            raw = {arm: counts[seed][arm]['correct'] for arm in terms}
            diff = sum(weight * raw[arm] for arm, weight in terms.items())
            differences.append(diff)
            cell_claim = _mapping(cell_claim, seed_location)
            _mapping(cell_claim.get('correct_by_arm'), f'{seed_location}.correct_by_arm', terms)
            _compare(cell_claim, {'correct_by_arm': raw, 'difference_pp': 100 * diff / n_rows}, seed_location)
        interval, _, _ = _interval(differences, n_rows, _T_DESCRIPTIVE)
        _compare(comparison, {'terms': terms, **interval}, location)
    anchor, _, _ = _interval([counts[seed][_ANCHOR]['correct'] for seed in _SEEDS], n_rows, _T_DESCRIPTIVE)
    _compare(claim.get('continuous_anchor'), {'arm': _ANCHOR, **anchor}, f'{where}.continuous_anchor')
    return len(expected_terms)


def _subset(summary, counts, masks, n_rows, t_critical, delta, *, inferential):
    where = 'full' if inferential else 'without_overlap'
    summary = _mapping(summary, where)
    reported = _mapping(summary.get('counts'), f'{where}.counts', _SEEDS)
    for seed in _SEEDS:
        cells = _mapping(reported[seed], f'{where}.counts.{seed}', _ARMS)
        for arm, metrics in counts[seed].items():
            _check_metrics(cells[arm], metrics, f'{where}.counts.{seed}.{arm}')

    _require('statistics' in summary, f'{where}.statistics: missing field')
    stats = summary['statistics']
    if not n_rows:
        _require(stats is None, f'{where}.statistics: must be null for an empty subset')
        return {'n_rows': 0, 'primary': None, 'n_auxiliary_comparisons': 0}
    _compare(stats, {'n_rows': n_rows, 'n_seeds': len(_SEEDS), 'seeds': list(range(len(_SEEDS)))},
             f'{where}.statistics')
    arms = _mapping(stats.get('per_arm'), f'{where}.statistics.per_arm', _ARMS)
    for arm, claim in arms.items():
        location = f'{where}.statistics.per_arm.{arm}.per_seed'
        per_seed = _mapping(_mapping(claim, location).get('per_seed'), location, _SEEDS)
        for seed, values in per_seed.items():
            correct = counts[seed][arm]['correct']
            _compare(values, {'correct': correct, 'accuracy_pp': 100 * correct / n_rows}, f'{location}.{seed}')

    location = f'{where}.statistics.primary'
    primary = _mapping(stats.get('primary'), location)
    metadata = {'confidence': .975, 'df': len(_SEEDS) - 1}
    if inferential:
        metadata['family_confidence'] = .95
    _compare(primary, metadata, location)
    for field, expected in (('t_critical', t_critical), ('delta_pp', delta)):
        _require(_finite(primary.get(field), f'{location}.{field}') == float(expected),
                 f'{location}.{field}: disagrees with review parameter')
    comparisons = _mapping(primary.get('comparisons'), f'{location}.comparisons', _PRIMARY)
    recomputed = _primary(counts, masks, n_rows, t_critical, delta, inferential=inferential)
    for contrast, expected in recomputed.items():
        comparison = f'{location}.comparisons.{contrast}'
        claim = _mapping(comparisons[contrast], comparison)
        _mapping(claim.get('per_seed'), f'{comparison}.per_seed', _SEEDS)
        _compare(claim, expected, comparison)
    n_aux = _check_auxiliary(stats.get('auxiliary'), counts, n_rows, f'{where}.statistics.auxiliary')
    return {'n_rows': n_rows, 'n_auxiliary_comparisons': n_aux,
            'primary': {name: {k: v for k, v in item.items() if k != 'per_seed'}
                        for name, item in recomputed.items()}}


def review(units: list[dict], panel: dict, full: dict, without_overlap: dict, *,
           t_critical: float, delta_pp: float) -> dict:
    """Audit all row-derived cell metrics and the registered paired statistics.

    Rejoin by physical row ID, check labels and the tie-to-zero predictions,
    and compare the metrics, primary contrasts, and descriptive auxiliaries on
    both subsets. Undefined metrics must be null. Counts and decisions are exact; finite
    display values are compared at 1e-12 absolute/relative tolerance. Raise
    ``ValueError`` on any mismatch, otherwise return a compact audit summary.
    """
    index, keep = _panel_rows(panel)
    t = Fraction(str(_finite(t_critical, 't_critical')))
    delta = Fraction(str(_finite(delta_pp, 'delta_pp')))
    _require(t > 0 and delta >= 0, 'expected positive t_critical and nonnegative delta_pp')
    counts = [{seed: {} for seed in _SEEDS} for _ in range(2)]
    masks = [{seed: {} for seed in _SEEDS} for _ in range(2)]
    n_units = len(_SEEDS) * len(_ARMS)
    for i, unit in enumerate(_array(units, 'units', n_units)):
        where = f'units[{i}]'
        unit = _mapping(unit, where)
        binding = _mapping(unit.get('binding'), f'{where}.binding')
        seed, arm = binding.get('seed'), binding.get('arm')
        _require(type(seed) is int and str(seed) in _SEEDS and type(arm) is str and arm in _ARMS,
                 f'{where}.binding: unexpected seed or arm')
        seed = str(seed)
        where = f'unit {seed}/{arm}'
        _require(arm not in counts[0][seed], f'{where}: repeated cell')
        rows = _unit_rows(unit.get('rows'), index, f'{where}.rows')
        for j, subset in enumerate((rows, [rows[k] for k in keep])):
            counts[j][seed][arm], masks[j][seed][arm] = _metrics(subset)
        _check_metrics(unit.get('counts'), counts[0][seed][arm], f'{where}.counts')
    return {
        'version': 'pa2-dev-review-v1', 'status': 'verified', 'n_units': n_units,
        'n_overlap_rows': len(index) - len(keep),
        'full': _subset(full, counts[0], masks[0], len(index), t, delta, inferential=True),
        'without_overlap': _subset(without_overlap, counts[1], masks[1], len(keep), t, delta, inferential=False),
    }
