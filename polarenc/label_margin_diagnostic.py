"""Saved-score, true-label margin distributions for the same PE2 checkpoints in two domains."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import numpy as np

from .yelp_metrics import paired_contrast
from .yelp_threshold_diagnostic import ARMS, PANEL, RUN, _digest, _read, _read_panel

SST_PLAN = '5fb96ffa0d305f3e4eb28818634b5f319c1cfb4db82bb470aed70cd1f0238b46'
SST_PANEL = '18841ac628b527dc12a36ef0dae6b7dff313dd17d26ac7c4585de56725acf84b'
DOMAINS = ('sst2', 'yelp')
LABELS = ('0', '1')
QUANTILES = (.10, .25, .50, .75, .90)
RADII = (.5, 1., 2.)
GRID = np.linspace(-8, 8, 641)  # Display range only: all table statistics use the full margins.


def describe(values):
    """Return raw-score quantiles and exact counts at deterministic cuts, including zero ties."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Expected a nonempty finite class margin vector')
    ordered = np.sort(values)
    bands = {}
    for r in RADII:
        lo = np.searchsorted(ordered, -r, side='left')
        zero = np.searchsorted(ordered, 0, side='right')
        hi = np.searchsorted(ordered, r, side='right')
        bands[str(r)] = [int(v) for v in (lo, zero - lo, hi - zero, len(values) - hi)]
    return dict(n=len(values), quantiles=np.quantile(values, QUANTILES).tolist(), bands=bands), (
        np.searchsorted(ordered, GRID, side='right') / len(values))


def _panel_inputs(sst, yelp):
    yp, yl, official = _read_panel(yelp)
    sp, sl, sr = (_read(sst / (f + '.json')) for f in ('plan', 'panel', 'summary'))
    if (_digest(sp) != SST_PLAN or _digest(sl) != SST_PANEL or sl['plan_digest'] != SST_PLAN
            or sp['yelp_run_digest'] != RUN or sp['yelp_panel_digest'] != PANEL
            or sr['status'] != 'complete' or sr['plan_digest'] != SST_PLAN or sr['panel_digest'] != SST_PANEL
            or sr['models'] != 20 or sl['ids'] != list(range(2, 874))
            or sl['labels'].count(0) != 428 or sl['labels'].count(1) != 444 or len(sl['labels']) != 872):
        raise ValueError('Expected the matching sealed SST-2 replay and Yelp panel')
    if [row['seed'] for row in sr['sst2_rows']] != list(range(10)):
        raise ValueError('SST-2 replay summaries are not in paired seed order')
    return yp, np.asarray(sl['labels'], dtype=bool), yl, sr['sst2_rows'], official


def _vector(file, metadata, labels, tp, fp, official=None):
    record = _read(file)
    score = record['score']
    if (record['metadata'] != metadata or record['record_digest'] != _digest(score)
            or (official is not None and score['metrics'] != official)):
        raise ValueError(f'Unexpected margin record provenance: {file}')
    m = np.asarray(score['margins'], dtype=np.float64)
    if (m.shape != labels.shape or not np.isfinite(m).all()
            or int(np.count_nonzero((m > 0) & labels)) != tp
            or int(np.count_nonzero((m > 0) & ~labels)) != fp):
        raise ValueError(f'Margins, labels or original decisions differ: {file}')
    return m, record['record_digest']


def _panels_summary(rows):
    def contrast(get, scale):
        levels = {d: {a: [get(row[d][a]) for row in rows] for a in ARMS} for d in DOMAINS}
        changes = {a: np.asarray(levels['yelp'][a]) - np.asarray(levels['sst2'][a]) for a in ARMS}
        return dict(means={d: {a: mean(levels[d][a]) * scale for a in ARMS} for d in DOMAINS},
                    yelp_minus_sst2={a: paired_contrast(changes[a], scale=scale) for a in ARMS},
                    change_MB_minus_SB=paired_contrast(changes['MB'] - changes['SB'], scale=scale))

    def error(cell, label, span, radius):
        row = cell[label]
        neg_far, neg_near, pos_near, pos_far = row['bands'][str(radius)]
        far, near = (neg_far, neg_near) if label == '1' else (pos_far, pos_near)
        return {'far': far, 'near': near, 'total': far + near}[span] / row['n']

    result = {}
    for label in LABELS:
        result[label] = dict(
            quantiles={str(q): contrast(lambda cell: cell[label]['quantiles'][i], 1.)
                       for i, q in enumerate(QUANTILES)},
            q90_minus_q10=contrast(lambda cell: cell[label]['quantiles'][4] - cell[label]['quantiles'][0], 1.),
            errors={str(r): {where: contrast(lambda cell: error(cell, label, where, r), 100.)
                             for where in ('total', 'near', 'far')} for r in RADII})
    return result


def analyze(sst, yelp):
    yp, sl, yl, srows, official = _panel_inputs(sst, yelp)
    rows = []
    ecdfs = {d: {a: {y: [] for y in LABELS} for a in ARMS} for d in DOMAINS}
    for seed in range(10):
        row = dict(seed=seed, sst2={}, yelp={}, record_digests={})
        for arm in ARMS:
            name = f'seed-{seed:02d}/{arm}'
            common = dict(seed=seed, arm=arm, **yp['cells'][name])
            source = srows[seed][arm]
            target = official[str(seed)][arm]
            a, sha_a = _vector(sst / f'seed-{seed:02d}-{arm}.json',
                               dict(plan_digest=SST_PLAN, panel_digest=SST_PANEL, **common),
                               sl, source['tp0'], source['fp0'])
            b, sha_b = _vector(yelp / name / 'margins.json', dict(run_digest=RUN, panel_digest=PANEL, **common),
                               yl, target['correct_by_label']['1'], 19000 - target['correct_by_label']['0'], target)
            row['record_digests'][arm] = dict(sst2=sha_a, yelp=sha_b)
            for domain, margins, labels in (('sst2', a, sl), ('yelp', b, yl)):
                row[domain][arm] = {}
                for label in LABELS:
                    row[domain][arm][label], curve = describe(margins[labels == (label == '1')])
                    ecdfs[domain][arm][label].append(curve)
        rows.append(row)
    curves = {d: {a: {y: np.mean(ecdfs[d][a][y], axis=0).tolist() for y in LABELS} for a in ARMS}
              for d in DOMAINS}
    return dict(status='complete', runs=dict(sst2=SST_PLAN, yelp=RUN), panels=dict(sst2=SST_PANEL, yelp=PANEL),
                quantile_probs=QUANTILES, band_radii=RADII, ecdf_grid=GRID.tolist(), ecdf=curves,
                rows=rows, summary=_panels_summary(rows))


def ecdf_svg(curves):
    colors = dict(MB='#ab4e12', SB='#156c8a')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="420" viewBox="0 0 1000 420" '
           'role="img" aria-label="Raw logit margin distributions split by true class, source and target domain">',
           '<rect width="100%" height="100%" fill="white"/>', '<g font-family="system-ui, sans-serif" fill="#263340">',
           '<text x="38" y="33" font-size="22" font-weight="bold">Raw margin distributions by true label</text>',
           '<text x="38" y="57" font-size="13">Mean of 10 empirical CDFs · Shading: [-1, +1] · Vertical line: original decision cutoff</text>']
    for j, (domain, arm) in enumerate(((d, a) for d in DOMAINS for a in ARMS)):
        x = 67 + j * 155
        dash = ' stroke-dasharray="5 3"' if domain == 'sst2' else ''
        name = 'SST-2' if domain == 'sst2' else 'Yelp'
        svg.append(f'<path d="M{x},82 h23" stroke="{colors[arm]}" stroke-width="2.5"{dash}/>'
                   f'<text x="{x+29}" y="86" font-size="13">{name} {arm}</text>')
    for j, label in enumerate(LABELS):
        x, y, w, h = 75 + 470 * j, 121, 386, 238
        pos = lambda m: x + (m + 8) * w / 16
        svg.append(f'<text x="{x}" y="{y-9}" font-size="15" font-weight="bold">True '
                   f'{"positive" if label == "1" else "negative"}</text>'
                   f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#fafbfc" stroke="#adb8c2"/>'
                   f'<rect x="{pos(-1)}" y="{y}" width="{w/8}" height="{h}" fill="#e9edf0"/>')
        for t in (0, 25, 50, 75, 100):
            py = y + h * (1 - t / 100)
            svg.append(f'<path d="M{x},{py} h{w}" stroke="#d9dfe4"/>'
                       f'<text x="{x-6}" y="{py+4}" font-size="11" text-anchor="end">{t}%</text>')
        for m in (-8, -4, -1, 0, 1, 4, 8):
            svg.append(f'<text x="{pos(m)}" y="{y+h+17}" font-size="11" text-anchor="middle">{m}</text>')
        svg.append(f'<path d="M{pos(0)},{y} v{h}" stroke="#65737f"/>')
        for domain in DOMAINS:
            for arm in ARMS:
                dash = ' stroke-dasharray="5 3"' if domain == 'sst2' else ''
                cdf = curves[domain][arm][label]
                pts = ' '.join(f'{pos(m):.2f},{y+h*(1-f):.2f}' for m, f in zip(GRID, cdf, strict=True))
                svg.append(f'<polyline points="{pts}" fill="none" stroke="{colors[arm]}" stroke-width="2.4"{dash}/>')
    svg.extend(('<text x="500" y="404" font-size="14" text-anchor="middle">Original margin (positive minus negative logit)</text>',
                '<text x="21" y="245" font-size="12" text-anchor="middle" transform="rotate(-90 21 245)">Share at or below margin</text>',
                '</g></svg>'))
    return '\n'.join(svg) + '\n'


def main(argv=None):
    import json
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--sst2', type=Path, default=Path('results/pe6d-sst2-v1'))
    parser.add_argument('--yelp', type=Path, default=Path('results/pe6-yelp-v2'))
    parser.add_argument('--output', type=Path, default=Path('results/pe6d-label-margins-v1'))
    args = parser.parse_args(argv)
    sst, yelp, output = (p.resolve() for p in (args.sst2, args.yelp, args.output))
    if output.exists() or any(p in output.parents for p in (sst, yelp)):
        parser.error('output must be a new directory outside the sealed input runs')
    summary = analyze(sst, yelp)
    output.mkdir()
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (output / 'label-margin-ecdf.svg').write_text(ecdf_svg(summary['ecdf']), encoding='utf-8')
    print(f'Verified all 40 raw margin vectors and wrote {output}')


if __name__ == '__main__':
    main()
