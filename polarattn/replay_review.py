"""Independent count/rank replay audit: reads diagnostic artifacts only, never models or corpora."""

from __future__ import annotations

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from math import exp, fsum, isclose, log1p, sqrt
from pathlib import Path

_P, _X, _S = 'pow2_l1', 'max_gap2', 'softmax'
_BASES = (_P, _X, _S)
_PP, _XP, _PX, _XX = (f'a/mass_{m}_shape_{s}' for m, s in ('pp', 'xp', 'px', 'xx'))
_NATIVE = 'b/original'
_TERMS_A = {
    'mass_change_at_p_shape': {_XP: Fraction(1), _PP: Fraction(-1)},
    'shape_change_at_p_mass': {_PX: Fraction(1), _PP: Fraction(-1)},
    'mass_by_shape_interaction': {_XX: Fraction(1), _PX: Fraction(-1), _XP: Fraction(-1), _PP: Fraction(1)},
}
_TERMS_B = {
    'fold_both_minus_native': {'b/fold_both': Fraction(1), _NATIVE: Fraction(-1)},
    'permute_k_mean_minus_native': {**{f'b/permute_k_{i}': Fraction(1, 4) for i in range(4)}, _NATIVE: Fraction(-1)},
}


def _check(ok, text):
    if not ok:
        raise ValueError(text)


def _sha(raw):
    return sha256(raw).hexdigest()


def _digest(value):
    return _sha(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def _signed(path):
    raw = path.read_bytes()
    doc = json.loads(raw)
    seal = doc.pop('sha256')
    _check(seal == _digest(doc), f'canonical digest changed: {path}')
    return doc, _sha(raw)


def _close(a, b):
    return isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def _rank_endpoint(endpoint, n, expected_classes):
    seen, correct, positives, negatives, twice_rank_sum = 0, 0, 0, 0, 0
    losses = []
    for score, pos, neg in endpoint['score_groups']:
        total = pos + neg
        twice_rank_sum += pos * (2 * seen + total + 1)
        seen += total
        positives += pos
        negatives += neg
        correct += pos if score > 0 else neg
        epsilon = log1p(exp(-abs(score)))
        losses.append(pos * (max(0., -score) + epsilon) + neg * (max(0., score) + epsilon))
    twice_u = twice_rank_sum - positives*(positives + 1)
    denom = 2 * positives * negatives
    _check(seen == n and (negatives, positives) == expected_classes and correct == endpoint['correct'], 'endpoint count mismatch')
    _check(twice_u == endpoint['auroc_numerator'] and denom == endpoint['auroc_denominator']
           and _close(endpoint['auroc'], twice_u / denom) and _close(endpoint['nll'], fsum(losses) / n),
           'endpoint rank or NLL disagrees with grouped records')
    return correct


def _paired(counts, n, expected):
    exact = [s / n for s in counts]
    width_numer = sum((a-b)**2 for a in exact for b in exact)
    sample_variance = width_numer / (2*10*9)
    center = sum(exact) / 10
    half_width = 2.2621571628540993 * sqrt(sample_variance / 10)
    for actual, raw in zip(expected['per_seed'], exact, strict=True):
        _check(_close(actual, float(raw)), 'per-seed contrast rounded inconsistently')
    _check(_close(expected['mean'], float(center)) and _close(expected['sample_sd'], sqrt(sample_variance))
           and _close(expected['ci95'][0], float(center) - half_width)
           and _close(expected['ci95'][1], float(center) + half_width), 'paired t estimate disagrees')
    return {'mean_pp': float(center * 100), 'ci95_pp': [100 * (float(center) - half_width), 100 * (float(center) + half_width)]}


def review(directory):
    directory = Path(directory)
    plan = json.loads((directory / 'plan.json').read_bytes())
    plan_id = plan.pop('plan_id')
    _check(_digest(plan) == plan_id and len(plan['sources']) == 30, 'bad replay plan identity/matrix')
    summary, summary_sha = _signed(directory / 'summary.json')
    _check(summary['plan_id'] == plan_id and summary['n_units'] == 30, 'bad published summary identity')
    n = plan['panel']['n']
    classes = tuple(plan['panel']['tensors']['class_counts'])
    correct = {b: [] for b in _BASES}
    n_branches = 0
    for source, expected_unit_sha in zip(plan['sources'], summary['unit_sha256_in_plan_order'], strict=True):
        c = source['cell']
        path = directory / 'units' / str(c['seed']) / f"{c['arm']}.json"
        unit, sha = _signed(path)
        _check(sha == expected_unit_sha and unit['binding']['checkpoint_sha256'] == source['checkpoint_sha256']
               and set(source['branches']) == set(unit['branches']), 'unit provenance or branch set mismatch')
        _check(c['seed'] == len(correct[c['mapping']]), 'seed order differs from the frozen pairing')
        cell_correct = {}
        for name, row in unit['branches'].items():
            obs = row['classification']
            before = _rank_endpoint(obs['native'], n, classes)
            after = _rank_endpoint(obs['branch'], n, classes)
            paired = obs['paired']
            gain, loss = paired['error_to_correct'], paired['correct_to_error']
            _check(after - before == gain - loss and paired['prediction_flips'] == gain + loss,
                   'paired accuracy disagrees with raw correctness')
            if name.startswith('a/'):
                _check(sum(b['score_changed'] for b in row['length_buckets'].values()) == 0, 'fixed A varied')
            cell_correct[name] = after
            n_branches += 1
        correct[c['mapping']].append(cell_correct)
    _check(n_branches == 440 and all(len(c) == 10 for c in correct.values()), 'incomplete diagnostic matrix')
    by_base = {}
    for base, arms in correct.items():
        out = {}
        for group, terms in (('d1_a', _TERMS_A), ('d1_b', _TERMS_B)):
            for name, term in terms.items():
                counts = [sum(v * a[k] for k, v in term.items()) for a in arms]
                stat = summary['analysis']['bases'][base][group][name]['estimates']['accuracy']
                out[name] = _paired(counts, n, stat)
        by_base[base] = out
    return {'status': 'independently_verified', 'plan_id': plan_id, 'summary_file_sha256': summary_sha,
            'n_sources': 30, 'n_branches': n_branches, 'n_rows': n, 'accuracy_contrasts_by_base': by_base}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(review(args.directory), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
