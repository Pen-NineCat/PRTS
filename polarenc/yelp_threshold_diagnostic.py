"""Post-hoc ROC diagnostic from PE6 scores only; never fit or select a cutoff."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .yelp_metrics import paired_contrast

RUN = '7c6a31f964be60d05479d02573c61dd8432113ad53c441565548365e44f8498c'
PANEL = '261c50d9b0e6a9e7adc5c8f728de27205eaf486fc59844e0fdd20b6e4925ade1'
ARMS = ('MB', 'SB')
FPR = (.10, .20, .25, .30, .40)


def _digest(value):
    source = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(source.encode('utf-8')).hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def roc_counts(scores, positive):
    """Return cumulative FP and TP, admitting each equal-score group at once."""
    if (scores.ndim != 1 or scores.shape != positive.shape or positive.dtype != np.bool_
            or not np.isfinite(scores).all() or not positive.any() or positive.all()):
        raise ValueError('ROC requires aligned finite scores and both classes')
    order = np.argsort(scores)[::-1]
    ordered = scores[order]
    ends = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]) + 1, len(scores)]
    tp = np.r_[0, np.cumsum(positive[order], dtype=np.int64)[ends - 1]]
    return np.r_[0, ends] - tp, tp


def _read_panel(source):
    plan, panel, summary = (_read(source / (name + '.json')) for name in ('plan', 'panel', 'summary'))
    if (_digest(plan) != RUN or _digest(panel) != PANEL or panel['run_digest'] != RUN
            or panel['ids'] != list(range(38000)) or len(panel['labels']) != 38000
            or panel['labels'].count(0) != 19000 or panel['labels'].count(1) != 19000
            or summary['run_digest'] != RUN or summary['panel_digest'] != PANEL
            or summary['status'] != 'complete' or summary['completed_cells'] != 60):
        raise ValueError('Expected the complete frozen PE6 panel and run')
    return plan, np.asarray(panel['labels'], dtype=bool), summary['results']['per_seed']


def _one_model(source, seed, arm, plan, positive, official):
    cell = f'seed-{seed:02d}/{arm}'
    raw = _read(source / cell / 'margins.json')
    score = raw['score']
    if (raw['metadata'] != dict(run_digest=RUN, panel_digest=PANEL, seed=seed, arm=arm, **plan['cells'][cell])
            or raw['record_digest'] != _digest(score) or score['metrics'] != official):
        raise ValueError(f'Margin provenance differs for {cell}')
    margins = np.asarray(score['margins'], dtype=np.float64)
    fp, tp = roc_counts(margins, positive)
    n_neg, n_pos = int(fp[-1]), int(tp[-1])
    # Exact trapezoid numerator in integer counts: pairs tied on the margin get half credit.
    auc = int(np.sum(np.diff(fp) * (tp[1:] + tp[:-1]))) / (2 * n_neg * n_pos)
    default_positive = margins > 0
    default_tp = int(np.count_nonzero(default_positive & positive))
    default_fp = int(np.count_nonzero(default_positive & ~positive))
    correct = default_tp + n_neg - default_fp
    if (auc != official['roc_auc'] or correct != official['correct'] or len(margins) != official['n']
            or default_tp + default_fp != official['predicted_positive']
            or {'0': n_neg - default_fp, '1': default_tp} != official['correct_by_label']):
        raise ValueError(f'Independent ROC or decision counts differ for {cell}')
    result = dict(auc=auc, accuracy=correct / len(margins), tpr0=default_tp / n_pos,
                  tnr0=1 - default_fp / n_neg, fpr0=default_fp / n_neg,
                  positive_rate0=(default_tp + default_fp) / len(margins),
                  tp0=default_tp, fp0=default_fp)
    return result, (fp / n_neg, tp / n_pos)


def compare(source):
    plan, positive, official = _read_panel(source)
    rows, curves = [], []
    metrics = ('accuracy', 'auc', 'tpr0', 'tnr0', 'positive_rate0')
    for seed in range(10):
        by_arm, by_roc = {}, {}
        for arm in ARMS:
            by_arm[arm], by_roc[arm] = _one_model(source, seed, arm, plan, positive, official[str(seed)][arm])
        # Interpolation only compares observed ROC shapes. It returns no score cutoff.
        # At a vertical segment and exact FPR, np.interp uses its upper endpoint.
        anchors = (*FPR, *(by_arm[a]['fpr0'] for a in ARMS))
        for arm in ARMS:
            y = np.interp(anchors, *by_roc[arm]).tolist()
            by_arm[arm]['tpr_at_fpr'] = y[:len(FPR)]
            by_arm[arm]['tpr_at_default_fpr'] = dict(zip(ARMS, y[len(FPR):]))
        rows.append(dict(seed=seed, **by_arm))
        curves.append(by_roc)

    def paired(get):
        diffs = [get(row['SB']) - get(row['MB']) for row in rows]
        return {**paired_contrast(diffs, scale=100), 'positive_seeds': sum(x > 0 for x in diffs)}

    result = dict(run_digest=RUN, panel_digest=PANEL, matched_fpr=list(FPR), rows=rows,
                  default_and_auc={m: {**{a: mean(row[a][m] for row in rows) for a in ARMS},
                                      'SB_minus_MB_pp': paired(lambda arm: arm[m])} for m in metrics},
                  tpr_at_matched_fpr=[paired(lambda arm: arm['tpr_at_fpr'][i]) for i in range(len(FPR))],
                  tpr_at_default_fpr={a: paired(lambda arm: arm['tpr_at_default_fpr'][a]) for a in ARMS})
    return result, curves


def roc_svg(rows, curves, *, sst2=False):
    """Small multiples of empirical ROCs; the dots are the original argmax points."""
    title, panel = ('SST-2 dev', '872 sentences') if sst2 else ('PE6 Yelp', '38,000 reviews')
    colors = dict(MB='#ac4e16', SB='#146b88')
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="505" viewBox="0 0 1000 505" '
                'role="img" aria-label="MB and SB ROC curves and original operating points by seed">',
                '<rect width="1000" height="505" fill="white"/>',
                '<g font-family="system-ui, sans-serif" fill="#263340">',
                f'<text x="27" y="35" font-size="21" font-weight="bold">{title} | ROC by training seed</text>',
                f'<text x="27" y="59" font-size="13">Dots: original margin &gt; 0 • Same {panel} in every panel</text>']
    for i, arm in enumerate(ARMS):
        x = 811 + 81 * i
        elements.append(f'<line x1="{x}" y1="36" x2="{x + 20}" y2="36" stroke="{colors[arm]}" stroke-width="3"/>'
                        f'<text x="{x + 26}" y="40" font-size="14">{arm}</text>')
    # A fine FPR grid is for drawing only; metrics use the exact tied-score ROC.
    grid = np.linspace(0, 1, 501)
    for row, auc_curves in zip(rows, curves):
        seed = row['seed']
        x, y, w = 54 + (seed % 5) * 188, 92 + (seed // 5) * 178, 130
        elements.append(f'<text x="{x}" y="{y - 8}" font-size="13">Seed {seed}</text>'
                        f'<rect x="{x}" y="{y}" width="{w}" height="{w}" fill="#fafbfc" stroke="#acb6c0"/>'
                        f'<path d="M{x},{y + w} L{x + w},{y}" fill="none" stroke="#acb6c0" stroke-dasharray="4 3"/>'
                        f'<text x="{x - 8}" y="{y + w + 15}" font-size="11">0</text>'
                        f'<text x="{x + w - 5}" y="{y + w + 15}" font-size="11">1</text>'
                        f'<text x="{x - 15}" y="{y + 5}" font-size="11">1</text>')
        for arm in ARMS:
            tpr = np.interp(grid, *auc_curves[arm])
            points = ' '.join(f'{x + w*a:.2f},{y + w*(1-b):.2f}' for a, b in zip(grid, tpr))
            dash = ' stroke-dasharray="4 2"' if arm == 'MB' else ''
            elements.append(f'<polyline points="{x},{y + w} {points}" fill="none" '
                            f'stroke="{colors[arm]}" stroke-width="1.7"{dash}/>')
        for arm in ARMS:
            px, py = x + w * row[arm]['fpr0'], y + w * (1 - row[arm]['tpr0'])
            elements.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.7" fill="{colors[arm]}" '
                            'stroke="white" stroke-width="1"/>')
    elements.extend(('<text x="500" y="459" text-anchor="middle" font-size="14">False positive rate</text>',
                     '<text x="19" y="243" transform="rotate(-90 19 243)" text-anchor="middle" '
                     'font-size="14">True positive rate</text>', '</g></svg>'))
    return '\n'.join(elements) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('results/pe6-yelp-v2'))
    parser.add_argument('--output', type=Path, default=Path('results/pe6-threshold-diagnostic-v1'))
    args = parser.parse_args(argv)
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents:
        parser.error('output must not write inside the frozen PE6 directory')
    if output.exists():
        parser.error('output must be a new directory')
    result, curves = compare(source)
    output.mkdir()
    (output / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (output / 'roc.svg').write_text(roc_svg(result['rows'], curves), encoding='utf-8')
    print(f'Verified and analyzed 20 saved margin vectors; wrote {output}')


if __name__ == '__main__':
    main()
