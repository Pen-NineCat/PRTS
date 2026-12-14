"""Independent PA-F rank and paired-correctness review from committed margins, no model or corpus I/O."""
from __future__ import annotations

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from math import exp, fsum, isclose, log1p, sqrt
from pathlib import Path


def _need(ok, msg):
    if not ok:
        raise ValueError(msg)


def _digest_json(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def _signed(path):
    raw = path.read_bytes()
    doc = json.loads(raw)
    claimed = doc.pop('sha256')
    _need(_digest_json(doc) == claimed, f'bad PA-F object checksum: {path}')
    return doc, sha256(raw).hexdigest()


def _review_arm(labels, margins, expected):
    groups = {}
    correct, p, n = 0, 0, 0
    contributions = []
    for y, margin in zip(labels, margins, strict=True):
        groups.setdefault(margin, [0, 0])[y] += 1
        p += y
        n += 1 - y
        hit = int(margin > 0.) == y
        correct += hit
        contributions.append(log1p(exp(-abs(margin))) + (0. if hit else abs(margin)))
    negatives_below = twice_u = 0
    for margin in sorted(groups):
        neg, pos = groups[margin]
        twice_u += pos * (2*negatives_below + neg)
        negatives_below += neg
    den = 2 * p * n
    _need(den > 0 and (correct, p, n) == (expected['correct'], *reversed(expected['class_counts'])), 'exact counts mismatch')
    _need(twice_u == expected['auroc_numerator'] and den == expected['auroc_denominator']
          and isclose(twice_u / den, expected['auroc'], abs_tol=1e-12, rel_tol=1e-12)
          and isclose(fsum(contributions) / len(labels), expected['nll'], abs_tol=1e-12, rel_tol=1e-12),
          'NLL or tie-aware pair-ranking mismatch')
    return correct


def review(directory):
    directory = Path(directory)
    plan = json.loads((directory / 'plan.json').read_bytes())
    identifier = plan.pop('plan_id')
    _need(_digest_json(plan) == identifier and plan['kind'] == 'pa-f-context-linear-v1', 'wrong PA-F plan identity')
    summary, summary_sha = _signed(directory / 'summary.json')
    _need(summary['plan_id'] == identifier and summary['n_sources'] == 10 and summary['n_probes'] == 20, 'bad PA-F summary')
    n = plan['panels']['internal']['n']
    common = None
    diffs = []
    for i, (source, receipt) in enumerate(zip(plan['sources'], summary['results_sha256_in_seed_order'], strict=True)):
        unit, actual = _signed(directory / 'units' / str(i) / 'result.json')
        _need(actual == receipt and unit['seed'] == source['cell']['seed'] == i and unit['binding']['plan_id'] == identifier,
              'PA-F source order or identity changed')
        labels = unit['labels']
        _need(len(labels) == n and (common is None or common == labels), 'PA-F label order differs between seeds')
        common = labels
        s, m = (_review_arm(labels, unit['margins'][arm], unit['internal']['arms'][arm]) for arm in ('signed', 'folded'))
        ps = unit['internal']['paired']
        a = b = 0
        for y, z_s, z_m in zip(labels, unit['margins']['signed'], unit['margins']['folded'], strict=True):
            if (z_s > 0.) != (z_m > 0.):
                a += int(z_s > 0.) == y
                b += int(z_m > 0.) == y
        _need((a, b, a+b) == (ps['signed_only'], ps['folded_only'], ps['prediction_flips']) and s - m == a - b,
              'PA-F paired example disagreement')
        diffs.append(100 * Fraction(a - b, n))
    _need(len(diffs) == 10, 'PA-F matrix incomplete')
    center = sum(diffs) / 10
    variance = (sum(x*x for x in diffs) - 10*center**2) / 9
    t = Fraction(str(plan['analysis']['t_critical']))
    expected_radius_sq = t*t*variance/10
    radius = sqrt(expected_radius_sq)
    lower, upper = float(center) - radius, float(center) + radius
    bound = Fraction(str(plan['analysis']['practical_pp']))
    signed = center - bound > 0 and (center - bound)**2 > expected_radius_sq
    folded = -bound - center > 0 and (bound + center)**2 > expected_radius_sq
    equivalent = bound - abs(center) > 0 and (bound - abs(center))**2 > expected_radius_sq
    verdict = ('signed_practical_advantage' if signed else 'folded_practical_advantage' if folded
               else 'approximately_equivalent' if equivalent else 'undetermined')
    after = summary['statistics']['primary_signed_minus_folded']
    for actual, expected in zip([float(center), sqrt(variance), lower, upper],
                                [after['mean_pp'], after['sample_sd_pp'], *after['ci95_pp']], strict=True):
        _need(isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12), 'independent PA-F interval mismatch')
    _need(after['verdict'] == verdict, 'independent PA-F verdict mismatch')
    return {'status': 'independently_verified', 'plan_id': identifier, 'summary_file_sha256': summary_sha,
            'n_sources': len(diffs), 'n_rows': n, 'mean_pp': float(center), 'ci95_pp': [lower, upper], 'verdict': verdict}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(review(args.directory), sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
