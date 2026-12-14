"""Render the PE9 four-arm comparison from aggregate evaluation summaries only."""
from __future__ import annotations

from html import escape
from math import ceil, floor, log10

from .adaptive_probe_analysis import ARMS, PRACTICAL_PP, SEEDS


_INK = '#172535'
_MUTED = '#4b5b70'
_GRID = '#e2e8ef'
_SIGNED = '#145d9c'
_FOLDED = '#a33e16'
_MARGIN = '#8b5e14'


def _text(x, y, value, attrs=''):
    return f'<text x="{x:.2f}" y="{y:.2f}"{attrs}>{escape(value)}</text>'


def _line(x1, y1, x2, y2, color, attrs=''):
    return (f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}"{attrs}/>')


def _axis(lo, hi):
    """Return a scaler and legible 1/2/5-spaced ticks for a nonempty domain."""
    target = (hi - lo) / 5
    unit = 10 ** floor(log10(target))
    step = next(multiplier * unit for multiplier in (1, 2, 5, 10) if multiplier * unit >= target)
    ticks = [i * step for i in range(ceil(lo / step), floor(hi / step) + 1)]

    def scale(value, start, end):
        return start + (end - start) * (value - lo) / (hi - lo)

    return scale, ticks


def _accuracy(svg, top, accuracy, axis):
    start, end = 174, 367
    bottom = top + 158
    scale, ticks = axis
    ys = {arm: scale(value, bottom, top + 27) for arm, value in accuracy.items()}
    anchor_end = ' text-anchor="end"'
    anchor_center = ' text-anchor="middle"'
    dash = ' stroke-dasharray="6 4"'
    for tick in ticks:
        y = scale(tick, bottom, top + 27)
        svg.append(_line(72, y, 484, y, _GRID))
        svg.append(_text(62, y + 4, f'{tick:g}', anchor_end + f' fill="{_MUTED}"'))
    svg.extend((
        _text(start, bottom + 24, 'Frozen', anchor_center),
        _text(end, bottom + 24, 'Unfrozen', anchor_center),
        _line(start, ys['FS'], end, ys['US'], _SIGNED, ' stroke-width="2.4"'),
        _line(start, ys['FA'], end, ys['UA'], _FOLDED, ' stroke-width="2.4"' + dash),
    ))
    for x, signed, folded, text_x, anchor in (
        (start, 'FS', 'FA', start - 12, anchor_end),
        (end, 'US', 'UA', end + 12, ''),
    ):
        y_signed, y_folded = ys[signed], ys[folded]
        separation = max(0, (16 - abs(y_signed - y_folded)) / 2)
        if y_signed > y_folded:
            separation = -separation
        for arm, y, label_y, color, radius, fill in (
            (signed, y_signed, y_signed - separation, _SIGNED, 5.5, 'white'),
            (folded, y_folded, y_folded + separation, _FOLDED, 3.5, _FOLDED),
        ):
            svg.append(f'<circle data-arm="{arm}" cx="{x}" cy="{y:.2f}" r="{radius}" '
                       f'fill="{fill}" stroke="{color}" stroke-width="2"/>')
            svg.append(_text(text_x, label_y + 4, f'{arm} {accuracy[arm]:.2f}%', anchor + f' fill="{color}"'))


def _interaction(svg, top, interaction, axis):
    left, right, bottom = 571, 942, top + 158
    scale, ticks = axis

    def x(value):
        return scale(value, left, right)

    low, high = interaction['interval_pp']
    mean = interaction['mean_pp']
    margin = PRACTICAL_PP
    band_left, band_right = x(-margin), x(margin)
    svg.append(_text(left, top, f'Mean {mean:+.2f} pp · 95% CI [{low:+.2f}, {high:+.2f}] pp',
                     ' font-weight="600"'))
    svg.append(f'<rect x="{band_left:.2f}" y="{top + 22}" width="{band_right - band_left:.2f}" '
               f'height="{bottom - top - 22}" fill="#fbf3e3"/>')
    for tick in ticks:
        px = x(tick)
        svg.append(_line(px, top + 22, px, bottom, _GRID))
        svg.append(_text(px, bottom + 20, f'{tick:g}', f' text-anchor="middle" fill="{_MUTED}"'))
    svg.append(_line(x(0), top + 22, x(0), bottom, _MUTED, ' data-reference-pp="0"'))
    for value in (-margin, margin):
        svg.append(_line(x(value), top + 22, x(value), bottom, _MARGIN,
                         f' stroke-dasharray="4 3" data-reference-pp="{value:g}"'))
    svg.append(_line(left, bottom, right, bottom, _MUTED))

    ci_y = top + 36
    svg.append(_line(x(low), ci_y, x(high), ci_y, _INK, ' stroke-width="2.5" data-interval="95%"'))
    for value in (low, high):
        svg.append(_line(x(value), ci_y - 5, x(value), ci_y + 5, _INK, ' stroke-width="2"'))
    svg.append(f'<rect data-mean="{mean:g}" x="{x(mean) - 4:.2f}" y="{ci_y - 4}" width="8" height="8" '
               f'fill="{_INK}" stroke="white"/>')

    svg.append(_text(left - 10, top + 45, 'Seed', f' text-anchor="end" fill="{_MUTED}"'))
    for i, (seed, value) in enumerate(zip(SEEDS, interaction['by_seed_pp'], strict=True)):
        y = top + 59 + i * 10
        svg.append(_text(left - 10, y + 3, str(seed), f' text-anchor="end" font-size="9" fill="{_MUTED}"'))
        svg.append(f'<circle data-seed="{seed}" cx="{x(value):.2f}" cy="{y}" r="3.2" fill="#405986">'
                   f'<title>Seed {seed}: {value:+.2f} pp</title></circle>')


def paint(summary) -> str:
    """Return a standalone SVG for ``best`` and ``final`` analyzer summaries.

    ``summary[phase]['analysis']`` is the aggregate returned by
    ``adaptive_probe_analysis.analyze_correct_counts``. No files are read or written.
    """
    rows = []
    for phase in ('best', 'final'):
        analysis = summary[phase]['analysis']
        rows.append(({arm: analysis['arm_values'][arm]['mean_accuracy_percent'] for arm in ARMS},
                     analysis['interaction']))

    accuracies = [value for accuracy, _ in rows for value in accuracy.values()]
    lo, hi = min(accuracies), max(accuracies)
    pad = max(.5, (hi - lo) * .12)
    accuracy_axis = _axis(max(0, lo - pad), min(100, hi + pad))
    effects = [-PRACTICAL_PP, PRACTICAL_PP]
    for _, interaction in rows:
        effects.extend((interaction['mean_pp'], *interaction['interval_pp'], *interaction['by_seed_pp']))
    lo, hi = min(effects), max(effects)
    pad = (hi - lo) * .1
    interaction_axis = _axis(lo - pad, hi + pad)

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="974" height="589" viewBox="0 0 974 589" '
           'role="img" aria-labelledby="figure-title figure-description">',
           '<title id="figure-title">PE9: Freeze × representation</title>',
           '<desc id="figure-description">Four arm means, ten paired seed interactions and 95% intervals '
           'for best and final checkpoints. Reference lines mark zero and the ±0.5 pp practical margin.</desc>',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<g font-family="system-ui, sans-serif" font-size="12" fill="{_INK}">',
           _text(28, 31, 'PE9: Freeze × representation', ' font-size="23" font-weight="700"'),
           _text(28, 54, 'Frozen → unfrozen compares treatments, not successive checkpoints.', f' fill="{_MUTED}"'),
           _text(28, 87, 'Four-arm mean accuracy (%)', ' font-size="16" font-weight="700"'),
           _text(531, 87, 'Paired interaction (pp)', ' font-size="16" font-weight="700"'),
           _line(28, 105, 50, 105, _SIGNED, ' stroke-width="2.4"'),
           _text(57, 109, 'Sign retained', f' fill="{_SIGNED}"'),
           _line(153, 105, 175, 105, _FOLDED, ' stroke-width="2.4" stroke-dasharray="6 4"'),
           _text(182, 109, 'Sign folded', f' fill="{_FOLDED}"'),
           _text(531, 109, 'Folded gain minus retained gain.', f' fill="{_MUTED}"')]
    for (accuracy, interaction), phase, label, top in zip(
        rows, ('best', 'final'), ('Best checkpoint · primary', 'Final checkpoint · sensitivity'), (150, 363), strict=True,
    ):
        svg.append(f'<g data-checkpoint="{phase}">')
        svg.append(_text(28, top, label, ' font-size="14" font-weight="700"'))
        _accuracy(svg, top, accuracy, accuracy_axis)
        _interaction(svg, top, interaction, interaction_axis)
        svg.append('</g>')
    svg.append(_text(531, 570, 'Solid reference: zero · Dashed references: ±0.5 pp practical margin',
                     f' fill="{_MUTED}"'))
    svg.append('</g></svg>')
    return '\n'.join(svg) + '\n'
