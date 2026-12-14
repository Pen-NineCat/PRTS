"""Verify PE7 saved margins and compare the two new panels to SST-2 and Yelp."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .label_margin_diagnostic import SST_PANEL, SST_PLAN, _panel_inputs, _vector
from .new_domain_metrics import paired_gap_change, summarize_domain
from .yelp_metrics import paired_contrast
from .yelp_threshold_diagnostic import ARMS, PANEL, RUN, _digest, _read

DOMAINS = ('sst2', 'yelp', 'amazon', 'tweet')
NAMES = ('SST-2 dev', 'Yelp', 'Amazon', 'TweetEval')


def _old_panels(sst, yelp):
    yp, sl, yl, srows, official = _panel_inputs(sst, yelp)
    old = {d: {} for d in DOMAINS[:2]}
    for seed in range(10):
        for d in old:
            old[d][seed] = {}
        for arm in ARMS:
            cell = f'seed-{seed:02d}/{arm}'
            common = dict(seed=seed, arm=arm, **yp['cells'][cell])
            source, target = srows[seed][arm], official[str(seed)][arm]
            old['sst2'][seed][arm], _ = _vector(sst / f'seed-{seed:02d}-{arm}.json',
                                                dict(plan_digest=SST_PLAN, panel_digest=SST_PANEL, **common),
                                                sl, source['tp0'], source['fp0'])
            old['yelp'][seed][arm], _ = _vector(yelp / cell / 'margins.json',
                                               dict(run_digest=RUN, panel_digest=PANEL, **common), yl,
                                               target['correct_by_label']['1'], 19000-target['correct_by_label']['0'],
                                               target)
    return yp, {d: summarize_domain(label, old[d]) for d, label in (('sst2', sl), ('yelp', yl))}


def verify_auc(scores, labels):
    """Independent average-rank calculation; do not use the PE7 pair-count metric."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    order = scores.argsort(kind='stable')
    ranks = np.empty(len(scores), dtype=np.int64)
    sorted_scores = scores[order]
    ends = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1, len(scores)]
    ranks[order] = np.repeat(ends[:-1] + ends[1:] + 1, np.diff(ends))  # Twice the one-based average rank.
    pos = int(labels.sum())
    return (int(ranks[labels].sum()) - pos * (pos + 1)) / (2 * pos * (len(scores) - pos))


def _new_panels(root, yelp_plan):
    plan, result = _read(root / 'plan.json'), _read(root / 'summary.json')
    run = _digest(plan)
    if (plan['stage'] != 'pe7-frozen-cross-domain' or plan['cells'] != {k: v for k, v in yelp_plan['cells'].items()
                                                                     if k.rsplit('/', 1)[-1] in ARMS}
            or result['status'] != 'complete' or result['run_digest'] != run or result['completed_cells'] != 40):
        raise ValueError('Expected complete PE7 with the same frozen original checkpoint identities')
    n_margins, results = 0, {}
    for domain in DOMAINS[2:]:
        panel = _read(root / domain / 'panel.json')
        label = np.asarray(panel['labels'])
        pin = _digest(panel)
        expected = result['by_domain'][domain]
        if (panel['run_digest'] != run or expected['panel_digest'] != pin or expected['completed_cells'] != 20
                or expected['metadata'] != panel['metadata'] or len(panel['ids']) != len(label)
                or panel['ids'] != sorted(set(panel['ids'])) or set(label) != {0, 1}):
            raise ValueError(f'Panel mismatch: {domain}')
        margins = {seed: {} for seed in range(10)}
        for seed in margins:
            for arm in ARMS:
                cell = f'seed-{seed:02d}/{arm}'
                record = _read(root / domain / cell / 'margins.json')
                score = record['score']
                expected_meta = dict(run_digest=run, panel_digest=pin, seed=seed, arm=arm, domain=domain,
                                     **plan['cells'][cell])
                m = np.asarray(score['margins'], dtype=np.float64)
                if (record['metadata'] != expected_meta or record['record_digest'] != _digest(score)
                        or m.shape != label.shape or not np.isfinite(m).all()):
                    raise ValueError(f'Saved record disagrees with PE7 plan: {domain}/{cell}')
                official = result['results'][domain]['rows'][seed][arm]
                pos = m[label == 1]
                neg = m[label == 0]
                if (int((pos > 0).sum()) != official['counts']['tp'] or int((neg <= 0).sum()) != official['counts']['tn']
                        or verify_auc(m, label) != official['roc_auc']):
                    raise ValueError(f'Independent count/AUROC mismatch: {domain}/{cell}')
                for radius, band in official['positive_misses'].items():
                    limit = -float(radius)
                    if (int((pos < limit).sum()) != band['far_count']
                            or int(((limit <= pos) & (pos <= 0)).sum()) != band['near_count']):
                        raise ValueError(f'Independent margin band mismatch: {domain}/{cell}')
                margins[seed][arm] = m
                n_margins += len(m)
        results[domain] = summarize_domain(label, margins)
        if results[domain] != result['results'][domain]:
            raise ValueError(f'Complete result differs after readback: {domain}')
    return run, n_margins, results


def _source_changes(per_domain):
    source = per_domain['sst2']['rows']
    contrasts = {}
    for d in DOMAINS[1:]:
        rows = per_domain[d]['rows']
        changes = {field: paired_gap_change(rows, source, field)
                   for field in ('tpr', 'tnr', 'roc_auc', 'balanced_accuracy')}
        for radius in ('0.5', '1.0', '2.0'):
            for band in ('near_rate', 'far_rate'):
                def select(arm):
                    return arm['positive_misses'][radius][band]
                by_arm = {a: [select(r[a]) - select(s[a]) for r, s in zip(rows, source, strict=True)] for a in ARMS}
                changes[f'positive_misses_{radius}_{band}'] = dict(
                    by_arm={a: paired_contrast(by_arm[a], scale=100) for a in ARMS},
                    SB_minus_MB_change=paired_gap_change(rows, source, select),
                )
        contrasts[d] = changes
    return contrasts


def overview_svg(panels):
    specs = (('Positive recall', 'tpr'), ('Negative recall', 'tnr'), ('AUROC', 'roc_auc'),
             ('Positive examples scored below -1', None))
    colors = {'MB': '#a84a16', 'SB': '#176b89'}
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="575" viewBox="0 0 1020 575" '
             'role="img" aria-label="Fixed models compared across SST-2, Yelp, Amazon, and TweetEval">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="system-ui, sans-serif" fill="#263340">',
             '<text x="25" y="33" font-size="21" font-weight="bold">Same 20 checkpoints, four sentiment panels</text>',
             '<text x="25" y="58" font-size="13">Means over ten seeds. SST-2 and Yelp are previously observed; Amazon and TweetEval are PE7.</text>']
    for i, arm in enumerate(ARMS):
        x = 854 + i * 74
        lines.append(f'<circle cx="{x}" cy="34" r="5" fill="{colors[arm]}"/>'
                     f'<text x="{x+10}" y="39" font-size="13">{arm}</text>')
    for index, (title, key) in enumerate(specs):
        x, y, w = 108 + (index % 2) * 509, 104 + (index // 2) * 220, 354
        lines.append(f'<text x="{x}" y="{y}" font-size="16" font-weight="bold">{title}</text>')
        for tick in range(5):
            px = x + w * tick / 4
            lines.append(f'<path d="M{px},{y+15} v143" stroke="#d9dfe5"/>'
                         f'<text x="{px}" y="{y+177}" font-size="11" text-anchor="middle">{tick*25}%</text>')
        for i, (domain, name) in enumerate(zip(DOMAINS, NAMES, strict=True)):
            py = y + 32 + 36 * i
            stats = panels[domain]
            entry = stats['default_and_auc'][key] if key else stats['positive_misses']['1.0']['far_rate']
            pref = ' font-weight="bold"' if i >= 2 else ''
            lines.append(f'<text x="{x-10}" y="{py+4}" font-size="12" text-anchor="end"{pref}>{name}</text>')
            a, b = (x + w * entry[arm] for arm in ARMS)
            lines.append(f'<line x1="{a:.2f}" y1="{py}" x2="{b:.2f}" y2="{py}" stroke="#94a3ae" stroke-width="2"/>')
            for arm, px in zip(ARMS, (a, b), strict=True):
                dy = -3 if arm == 'MB' else 3
                lines.append(f'<circle cx="{px:.2f}" cy="{py+dy}" r="5.1" fill="{colors[arm]}" stroke="white"/>')
    lines.append('</g></svg>')
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('results/pe7-new-domains-v1'))
    parser.add_argument('--sst2', type=Path, default=Path('results/pe6d-sst2-v1'))
    parser.add_argument('--yelp', type=Path, default=Path('results/pe6-yelp-v2'))
    parser.add_argument('--output', type=Path, default=Path('results/pe7-review-v1'))
    args = parser.parse_args(argv)
    source, sst, yelp, out = (p.resolve() for p in (args.source, args.sst2, args.yelp, args.output))
    if out.exists() or any(p in out.parents for p in (source, sst, yelp)):
        parser.error('output must be a new directory outside sealed inputs')
    yp, old = _old_panels(sst, yelp)
    run, n, new = _new_panels(source, yp)
    panels = {**old, **new}
    report = dict(status='complete', run_digest=run, independent_verified_margin_count=n,
                  panels=panels, relative_to_sst2=_source_changes(panels))
    out.mkdir()
    (out / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                      encoding='utf-8')
    (out / 'four-panels.svg').write_text(overview_svg(panels), encoding='utf-8')
    print(f'Independently verified {n} new margins; wrote four-panel comparison to {out}')


if __name__ == '__main__':
    main()
