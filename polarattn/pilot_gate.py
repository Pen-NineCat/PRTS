"""PA1 §3 admission from one complete dose of internal validation audits."""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from math import isfinite

# Same physical arms as fixtures.ARMS, without importing its training dependencies.
_ARMS = (
    ('signed', 'pow2_l1'), ('signed', 'max_gap2'), ('signed', 'softmax'),
    ('magnitude', 'pow2_l1'), ('magnitude', 'max_gap2'), ('magnitude', 'softmax'),
    ('binary', 'pow2_l1'), ('binary', 'max_gap2'), ('continuous', 'softmax'),
)
_DOSE = {(seed, *arm) for seed in (100, 101) for arm in _ARMS}
_ANCHORS = {('binary', 'pow2_l1'), ('continuous', 'softmax')}
_SITES = ('embed', 'deep', 'q', 'k')
_QUANT_COUNTS = ('pos', 'neg', 'event', 'near_pos', 'near_neg', 'tie_pos', 'tie_neg', 'denominator')
_QUANT_MOMENTS = ('theta', 'window')
_MIX_COUNTS = ('legal_pairs', 'legal_product_coordinates', 'score_pos', 'score_neg', 'score_zero',
               'valid_rows', 'empty_rows', 'zero_score_rows')
_MIX_OPTIONAL = ('coactive_pairs', 'coactive_products', 'same_products', 'opposite_products')
_BUCKETS = ('1', '2-7', '8-31', '32+')
_BUCKET_COUNTS = ('rows', 'zero_score_rows', 'nonzero_weight_rows')
_BUCKET_MOMENTS = ('l1_sum', 'cancellation_sum', 'max_abs_weight_sum', 'context_rms_sum',
                   'abs_weight_entropy_sum')


def _require(ok, where, message):
    if not ok:
        raise ValueError(f'{where}: {message}')


def _fields(value, keys, where):
    _require(isinstance(value, Mapping), where, 'expected a mapping')
    _require(value.keys() == set(keys), where, f'expected fields {sorted(keys)}')
    return value


def _count(value, where):
    _require(type(value) is int and value >= 0, where, 'expected a nonnegative integer')
    return value


def _moment(value, where):
    _require(type(value) in (int, float) and value >= 0, where, 'expected a finite nonnegative number')
    try:
        finite = isfinite(value)
    except OverflowError:
        finite = False
    _require(finite, where, 'expected a finite nonnegative number')
    return float(value)


def _columns(raw, counts, moments, shape, where):
    """Read field-major audit arrays into flat, validated group records."""
    def flatten(values, dims, check, path):
        if not dims:
            return [check(values, path)]
        _require(isinstance(values, list) and len(values) == dims[0], path, f'expected shape {dims}')
        return [v for i, row in enumerate(values) for v in flatten(row, dims[1:], check, f'{path}[{i}]')]

    columns = {key: flatten(raw[key], shape, check, f'{where}.{key}')
               for keys, check in ((counts, _count), (moments, _moment)) for key in keys}
    return [dict(zip(columns, values, strict=True)) for values in zip(*columns.values(), strict=True)]


def _fraction(num, den):
    return num / den if den else None


def _quantizers(raw, mode, shape, channels, valid_tokens, where):
    _fields(raw, _QUANT_COUNTS + _QUANT_MOMENTS, where)
    groups = _columns(raw, _QUANT_COUNTS, _QUANT_MOMENTS, shape, where)
    for index, group in enumerate(groups):
        path = f'{where} group {index}'
        den, pos, neg, events = (group[k] for k in ('denominator', 'pos', 'neg', 'event'))
        _require(den == valid_tokens * channels, path, 'denominator disagrees with valid rows and width')
        _require(pos + neg + group['tie_pos'] + group['tie_neg'] <= den, path, 'tail/tie counts exceed denominator')
        for side in ('pos', 'neg'):
            _require(group[f'tie_{side}'] <= group[f'near_{side}'] <= den, path, 'near/tie counts do not reconcile')
        _require(events == (pos if mode == 'binary' else pos + neg), path, 'event count disagrees with raw tails')
        _require(group['theta'] > 0 and group['window'] > 0, path, 'theta and window must be positive')
        group.update(event_rate=_fraction(events, den), pos_rate=_fraction(pos, den), neg_rate=_fraction(neg, den),
                     # Binary negative tails are only probes, not events.
                     negative_event_share=_fraction(neg, events) if mode != 'binary' else None)
    return groups


def _mixing(raw, mode, mapping, shape, channels, valid_n, where):
    _fields(raw, _MIX_COUNTS + _MIX_OPTIONAL + ('buckets',), where)
    applicable = {key for key in _MIX_OPTIONAL if mode == 'signed'}
    if mode not in ('signed', 'continuous'):
        applicable = {'coactive_pairs', 'coactive_products'}
    for key in set(_MIX_OPTIONAL) - applicable:
        _require(raw[key] is None, f'{where}.{key}', 'expected null for this Q/K mode')
    groups = _columns(raw, _MIX_COUNTS + tuple(k for k in _MIX_OPTIONAL if k in applicable), (), shape, where)
    raw_buckets = _fields(raw['buckets'], _BUCKETS, f'{where}.buckets')
    buckets = {}
    for key in _BUCKETS:
        path = f'{where}.buckets.{key}'
        _fields(raw_buckets[key], _BUCKET_COUNTS + _BUCKET_MOMENTS, path)
        buckets[key] = _columns(raw_buckets[key], _BUCKET_COUNTS, _BUCKET_MOMENTS, shape, path)

    mask_counts = None
    for index, group in enumerate(groups):
        path = f'{where} group {index}'
        rows, pairs, zero_rows = (group[k] for k in ('valid_rows', 'legal_pairs', 'zero_score_rows'))
        pos, neg, zero = (group[k] for k in ('score_pos', 'score_neg', 'score_zero'))
        _require(rows >= valid_n and pairs >= rows, path, 'not enough valid rows or legal pairs')
        _require(group['legal_product_coordinates'] == pairs * channels, path, 'legal product coordinates disagree')
        _require(pos + neg + zero == pairs, path, 'score sign counts do not sum to legal pairs')
        _require(zero_rows <= rows and zero_rows <= zero and rows - zero_rows <= pos + neg, path,
                 'zero-score rows disagree with score counts')

        group_buckets = {key: values[index] for key, values in buckets.items()}
        for key, b in group_buckets.items():
            _require(b['zero_score_rows'] <= b['rows'], path, f'zero scores exceed rows in bucket {key}')
            expected_nonzero = b['rows'] - b['zero_score_rows'] if mapping == 'pow2_l1' else b['rows']
            _require(b['nonzero_weight_rows'] == expected_nonzero, path, f'weight rows disagree in bucket {key}')
            for moment in _BUCKET_MOMENTS:
                den = b['nonzero_weight_rows'] if moment == 'abs_weight_entropy_sum' else b['rows']
                _require(den > 0 or b[moment] == 0, path, f'nonzero {moment} without rows in bucket {key}')
                b[moment.removesuffix('_sum') + '_mean'] = _fraction(b[moment], den)
        bucket_rows = tuple(b['rows'] for b in group_buckets.values())
        _require(sum(bucket_rows) == rows and sum(b['zero_score_rows'] for b in group_buckets.values()) == zero_rows,
                 path, 'bucket row counts do not reconcile')
        min_pairs = sum(n * low for n, low in zip(bucket_rows, (1, 2, 8, 32), strict=True))
        max_short_pairs = sum(n * high for n, high in zip(bucket_rows[:3], (1, 7, 31), strict=True))
        _require(pairs >= min_pairs and (bucket_rows[-1] or pairs <= max_short_pairs), path,
                 'legal pairs disagree with key-count buckets')
        mask = (rows, pairs, group['empty_rows'], bucket_rows)
        _require(mask_counts is None or mask_counts == mask, path, 'mask counts differ across slots or heads')
        mask_counts = mask

        group.update({key: None for key in _MIX_OPTIONAL if key not in applicable})
        active_pairs, products = group['coactive_pairs'], group['coactive_products']
        if active_pairs is not None:
            _require(pos + neg <= active_pairs <= pairs and active_pairs <= products <= active_pairs * channels,
                     path, 'coactivity counts disagree with legal pairs, scores or width')
            if mode == 'signed':
                same, opposite = group['same_products'], group['opposite_products']
                _require(same + opposite == products and pos <= same and neg <= opposite, path,
                         'signed products do not reconcile with coactivity and scores')
            else:
                _require(neg == 0 and active_pairs == pos, path, 'unsigned scores disagree with coactivity')

        long_rows = group_buckets['8-31']['rows'] + group_buckets['32+']['rows']
        long_zero = group_buckets['8-31']['zero_score_rows'] + group_buckets['32+']['zero_score_rows']
        group.update(buckets=group_buckets, long_rows=long_rows, long_zero_score_rows=long_zero,
                     long_zero_score_rate=_fraction(long_zero, long_rows),
                     coactive_pair_rate=_fraction(active_pairs, pairs) if active_pairs is not None else None,
                     opposite_product_share=_fraction(group['opposite_products'], products) if mode == 'signed' else None,
                     negative_score_rate=_fraction(neg, pairs))
    return groups, mask_counts


def _matrix(flat, heads):
    return [flat[i:i + heads] for i in range(0, len(flat), heads)]


def _failure_order(row):
    return (row['seed'], row.get('qk_mode', ''), row.get('mapping', ''), row['gate'], row.get('site', ''),
            row.get('step', -1), row.get('head', -1))


def evaluate_dose(cells, *, steps, heads, width, discrete_parameters, expected_steps, valid_n, majority_correct) -> dict:
    """Return a JSON-compatible PA1 decision for the exact 18-cell matrix.

    ``cells`` contains the plain audits returned by ``audit_best``, not audit
    wrappers. Invalid identities, budgets, shapes or inconsistent counts raise
    ``ValueError``. Well-formed but inadequate exposure/accuracy/rates return
    ``passed=False``. Output keeps count denominators, per-group rates as
    fractions in [0, 1] (null if undefined), and sorted failures. Failure
    coordinates ``step`` and ``head`` are zero-based.
    """
    for key, value in (('steps', steps), ('heads', heads), ('width', width), ('discrete_parameters', discrete_parameters),
                       ('expected_steps', expected_steps), ('valid_n', valid_n)):
        _require(_count(value, key) > 0, key, 'must be positive')
    _require(width % heads == 0, 'width', 'heads must divide width')
    _require(discrete_parameters > 2 * steps * heads, 'discrete_parameters', 'continuous count must be positive')
    _require((valid_n + 1) // 2 <= _count(majority_correct, 'majority_correct') <= valid_n,
             'majority_correct', 'must be a binary majority count on the validation split')
    _require(isinstance(cells, list), 'cells', 'expected a list of cell mappings')
    indexed = {}
    for i, cell in enumerate(cells):
        where = f'cells[{i}]'
        _fields(cell, ('seed', 'qk_mode', 'mapping', 'params', 'completed_steps', 'audit'), where)
        seed, mode, mapping = cell['seed'], cell['qk_mode'], cell['mapping']
        _require(type(seed) is int and isinstance(mode, str) and isinstance(mapping, str), where, 'invalid cell identity')
        key = (seed, mode, mapping)
        _require(key in _DOSE, where, f'unexpected cell {key!r}')
        _require(key not in indexed, where, f'duplicate cell {key!r}')
        indexed[key] = cell
    _require(indexed.keys() == _DOSE, 'cells', f'missing cells {sorted(_DOSE - indexed.keys())}')

    failures, reports, spreads = [], [], []
    rates = {}
    dose_mask_counts = None

    def require_rate(gate, location, numerator, denominator, *, low=None, high=None):
        if denominator:
            rate = Fraction(numerator, denominator)
            if (low is None or rate >= low) and (high is None or rate <= high):
                return
        failures.append({'gate': gate, **location, 'numerator': numerator, 'denominator': denominator,
                         'rate': _fraction(numerator, denominator), 'min_rate': float(low) if low is not None else None,
                         'max_rate': float(high) if high is not None else None,
                         'reason': 'out_of_bounds' if denominator else 'zero_denominator'})

    shape = (steps, heads)
    for (seed, mode, mapping), cell in sorted(indexed.items()):
        identity = {'seed': seed, 'qk_mode': mode, 'mapping': mapping}
        where = f'cell {(seed, mode, mapping)!r}'
        expected_params = discrete_parameters - (2 * steps * heads if mode == 'continuous' else 0)
        _require(_count(cell['params'], where) == expected_params, where, f'params must be {expected_params}')
        _require(_count(cell['completed_steps'], where) == expected_steps, where,
                 f'completed_steps must be {expected_steps}')
        audit = _fields(cell['audit'], ('n', 'correct', 'best_epoch', 'quantizers', 'mixing'), f'{where}.audit')
        _require(_count(audit['n'], where) == valid_n, where, 'audit.n disagrees with the validation split')
        correct = _count(audit['correct'], f'{where}.correct')
        _require(correct <= valid_n, where, 'audit.correct exceeds audit.n')
        epoch = _count(audit['best_epoch'], f'{where}.best_epoch')
        _require(1 <= epoch <= min(4, expected_steps), where, 'best_epoch outside the PA1 budget')
        mixing, mask_counts = _mixing(audit['mixing'], mode, mapping, shape, width // heads, valid_n, f'{where}.mixing')
        _require(dose_mask_counts is None or dose_mask_counts == mask_counts, where,
                 'mask counts disagree across cells on the shared validation split')
        dose_mask_counts = mask_counts
        valid_tokens = mask_counts[0]

        if (mode, mapping) in _ANCHORS and 20 * (correct - majority_correct) < valid_n:
            failures.append({'gate': 'accuracy', **identity, 'correct': correct, 'n': valid_n,
                             'majority_correct': majority_correct,
                             'min_correct': majority_correct + (valid_n + 19) // 20})

        quant = _fields(audit['quantizers'], _SITES, f'{where}.quantizers')
        quant_reports = {}
        for site in _SITES:
            qk = site in ('q', 'k')
            path = f'{where}.quantizers.{site}'
            if qk and mode == 'continuous':
                _require(quant[site] is None, path, 'expected null for continuous Q/K')
                quant_reports[site] = None
                continue
            groups = _quantizers(quant[site], mode if qk else 'binary', shape if qk else (steps,),
                                 width // heads if qk else width, valid_tokens, path)
            quant_reports[site] = _matrix(groups, heads) if qk else groups
            if mode == 'continuous':
                continue
            for i, group in enumerate(groups):
                step, head = divmod(i, heads) if qk else (i, None)
                location = {**identity, 'site': site, 'step': step}
                if head is not None:
                    location['head'] = head
                den, event = group['denominator'], group['event']
                rates.setdefault((seed, site, step, head), []).append((Fraction(event, den), mode, mapping, event, den))
                require_rate('event_rate', location, event, den, low=Fraction(17, 100), high=Fraction(23, 100))
                if qk and mode in ('signed', 'magnitude'):
                    require_rate('positive_tail', location, group['pos'], den, low=Fraction(1, 200))
                    require_rate('negative_tail', location, group['neg'], den, low=Fraction(1, 200))
                    require_rate('negative_event_share', location, group['neg'], event,
                                 low=Fraction(1, 10), high=Fraction(9, 10))

        if mode == 'signed':
            for i, group in enumerate(mixing):
                step, head = divmod(i, heads)
                location = {**identity, 'step': step, 'head': head}
                require_rate('coactive_pairs', location, group['coactive_pairs'], group['legal_pairs'], low=Fraction(1, 20))
                require_rate('opposite_products', location, group['opposite_products'], group['coactive_products'],
                             low=Fraction(1, 10), high=Fraction(9, 10))
                require_rate('negative_scores', location, group['score_neg'], group['legal_pairs'], low=Fraction(1, 100))
                require_rate('long_zero_score_rows', location, group['long_zero_score_rows'], group['long_rows'],
                             high=Fraction(1, 4))

        reports.append({**identity, 'params': cell['params'], 'completed_steps': cell['completed_steps'],
                        'n': valid_n, 'correct': correct, 'best_epoch': epoch, 'accuracy': correct / valid_n,
                        'quantizers': quant_reports, 'mixing': _matrix(mixing, heads)})

    def endpoint(observation):
        rate, mode, mapping, numerator, denominator = observation
        return {'qk_mode': mode, 'mapping': mapping, 'numerator': numerator, 'denominator': denominator,
                'rate': float(rate)}

    for (seed, site, step, head), observations in sorted(rates.items()):
        first, last = min(observations), max(observations)
        spread = last[0] - first[0]
        row = {'seed': seed, 'site': site, 'step': step, 'min': endpoint(first), 'max': endpoint(last),
               'spread': float(spread), 'max_spread': 0.03}
        if head is not None:
            row['head'] = head
        spreads.append(row)
        if spread > Fraction(3, 100):
            failures.append({'gate': 'rate_spread', **row})

    return {'passed': not failures, 'failures': sorted(failures, key=_failure_order), 'cells': reports,
            'rate_spreads': spreads}
