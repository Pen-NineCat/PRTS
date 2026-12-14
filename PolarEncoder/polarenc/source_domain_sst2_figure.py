"""Render the PE8X exploratory fixed-target summary as a standalone SVG."""

from html import escape
from math import ceil, isfinite


_STAGES = (('best', 'Selected checkpoint'), ('final', 'Final checkpoint (epoch 6)'))
_CELLS = (
    ('amazon/MB', 'Amazon train · MB', '#a34116'),
    ('amazon/SB', 'Amazon train · SB', '#135c9c'),
    ('sst2/MB', 'SST-2 train · MB', '#a34116'),
    ('sst2/SB', 'SST-2 train · SB', '#135c9c'),
)
_CONTRASTS = (
    ('amazon-gap', 'Amazon SB − MB', '#135c9c'),
    ('interaction', 'Interaction', '#623784'),
)
_MARGIN_PP = 2


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError('Expected a finite numeric summary value')
    return value


def _estimate(stats):
    mean = _number(stats['mean_pp'])
    low, high = map(_number, stats['interval_pp'])
    if not low <= mean <= high:
        raise ValueError('Expected interval_pp bounds to enclose mean_pp')
    return mean, low, high


def _signed(value):
    return f'{value:+.2f}'.replace('-', '−') if abs(value) >= 0.005 else '0.00'


def paint(summary) -> str:
    """Return SVG for ``summary['best']`` and ``summary['final']``.

    Each stage supplies ``interaction`` from ``analyze_positive_counts`` and a
    separate ``amazon_gap`` with the paired 95% interval (not the multiplicity-
    adjusted support interval). Only means and intervals are rendered.
    """
    stage_data = {}
    for stage, _ in _STAGES:
        interaction = summary[stage]['interaction']
        recalls = [_number(interaction['arm_values'][cell]['mean_tpr_percent']) for cell, _, _ in _CELLS]
        if any(not 0 <= recall <= 100 for recall in recalls):
            raise ValueError('Expected mean_tpr_percent in [0, 100]')
        contrasts = (_estimate(summary[stage]['amazon_gap']), _estimate(interaction['primary']))
        stage_data[stage] = recalls, contrasts

    # Both stages and both contrasts share one symmetric scale, including all CI bounds.
    extent = max(max(-low, high) for _, contrasts in stage_data.values() for _, low, high in contrasts)
    limit = max(4, ceil(extent * 1.1))

    def recall_x(value):
        return 205 + 263 * (value / 100)

    def contrast_x(value):
        return 851 + 108 * (value / limit)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="626" viewBox="0 0 1160 626"'
        ' role="img" aria-labelledby="title desc">',
        '<title id="title">PE8X exploratory evaluation on the fixed SST-2 dev target</title>',
        '<desc id="desc">Four mean positive-class recalls and paired contrasts at the selected and final '
        'checkpoints. Both training sources use the same previously revealed SST-2 dev target, not a new '
        'blind test. Intervals reflect paired-seed variation on this target.</desc>',
        '<rect width="1160" height="626" fill="#fff"/>',
        '<g font-family="Segoe UI, Arial, sans-serif" fill="#173047">',
    ]

    def text(x, y, label, *, size=13, fill='#173047', weight=400, anchor='start'):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>')

    def line(x1, y1, x2, y2, stroke, *, width=1, attrs=''):
        svg.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                   f'stroke="{stroke}" stroke-width="{width}"{attrs}/>')

    def dot(x, y, color):
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5" fill="{color}"/>')

    text(40, 33, 'PE8X  /  EXPLORATORY EVALUATION', size=12, weight=700, fill='#135c9c')
    text(40, 67, 'Training source on a fixed SST-2 dev target', size=28, weight=700)
    text(40, 94, 'Amazon train vs SST-2 train • Same, previously revealed SST-2 dev split; not a new blind test.',
         size=15, fill='#495c71')

    for x in (40, 586):
        svg.append(f'<rect x="{x}" y="116" width="534" height="442" rx="9" fill="#fff" stroke="#dce4eb"/>')

    text(60, 146, 'Positive-class recall', size=18, weight=700)
    text(60, 169, 'Mean across seeds (%) • MB folded, SB signed', fill='#495c71')
    for tick in range(0, 101, 25):
        x = recall_x(tick)
        line(x, 210, x, 544, '#e5ebf0')
        text(x, 201, f'{tick}%', anchor='middle', fill='#495c71')

    text(606, 146, 'Paired contrasts', size=18, weight=700)
    text(606, 169, 'Mean [95% CI] in percentage points (pp)', fill='#495c71')
    guide_left, guide_right = (contrast_x(v) for v in (-_MARGIN_PP, _MARGIN_PP))
    svg.append(f'<rect x="{guide_left:.2f}" y="210" width="{guide_right - guide_left:.2f}" '
               'height="334" fill="#eef4f5"/>')
    for tick in (-limit, 0, limit):
        x = contrast_x(tick)
        line(x, 210, x, 544, '#8797a6' if tick == 0 else '#e5ebf0', attrs=f' data-tick-pp="{tick}"')
        text(x, 201, (f'{tick:+d}' if tick else '0').replace('-', '−'), anchor='middle', fill='#495c71')
    for guide in (-_MARGIN_PP, _MARGIN_PP):
        x = contrast_x(guide)
        line(x, 210, x, 544, '#4c7b82', attrs=f' stroke-dasharray="4 3" data-guide-pp="{guide}"')

    # Keep the two stages aligned between panels.
    for (stage, label), top in zip(_STAGES, (234, 408), strict=True):
        recalls, contrasts = stage_data[stage]
        svg.append(f'<g data-stage="{stage}">')
        text(60, top, label, size=15, weight=700)
        text(606, top, label, size=15, weight=700)
        for i, ((cell, cell_label, color), recall) in enumerate(zip(_CELLS, recalls, strict=True)):
            y = top + 27 + i * 29
            svg.append(f'<g data-cell="{cell}">')
            text(60, y + 4, cell_label)
            line(recall_x(0), y, recall_x(100), y, '#e5ebf0')
            dot(recall_x(recall), y, color)
            text(553, y + 4, f'{recall:.2f}%', anchor='end', weight=600)
            svg.append('</g>')
        for i, ((key, name, color), (mean, low, high)) in enumerate(zip(_CONTRASTS, contrasts, strict=True)):
            y = top + 39 + i * 65
            svg.append(f'<g data-contrast="{key}">')
            text(606, y + 4, name)
            x1, x2 = contrast_x(low), contrast_x(high)
            line(x1, y, x2, y, color, width=2, attrs=' class="confidence-interval"')
            for x in (x1, x2):
                line(x, y - 5, x, y + 5, color, width=2)
            dot(contrast_x(mean), y, color)
            text(974, y + 4, f'{_signed(mean)} [{_signed(low)}, {_signed(high)}]', size=12, fill=color)
            svg.append('</g>')
        svg.append('</g>')

    line(42, 579, 65, 579, '#4c7b82', attrs=' stroke-dasharray="4 3"')
    text(73, 583, '±2 pp practical reference guides (exploratory)', fill='#495c71')
    text(416, 583, 'Interaction = (SB − MB) with Amazon training − (SB − MB) with SST-2 training.', fill='#495c71')
    text(40, 605, 'Intervals reflect paired-seed variation on the fixed SST-2 dev split, not uncertainty on new texts.',
         fill='#495c71')
    return '\n'.join([*svg, '</g></svg>', ''])
