"""Internal-validation exposure checks. No code in this module reads held-out samples."""

from fractions import Fraction
from itertools import combinations
import math

import numpy as np
import torch
from torch.nn import functional as F

from .runner import _batch

COUNTS = ('pos', 'neg', 'event', 'near_pos', 'near_neg')
SITES = ('embed', 'deep')


def entropy(counts):
    n = sum(counts)
    return -sum((x / n) * math.log2(x / n) for x in counts if x) if n else 0.


@torch.no_grad()
def audit_model(model, split, batch_size, device, should_stop=lambda: False):
    model.eval()
    n = len(split.labels)
    correct, nll = 0, 0.
    site_stats = {}
    for start in range(0, n, batch_size):
        if should_stop():
            return None
        x, valid, y = _batch(split, slice(start, start + batch_size), device)
        logits, _, info = model(x, valid, details=True)
        correct += int((logits.argmax(-1) == y).sum())
        nll += float(F.cross_entropy(logits, y, reduction='sum'))
        host_valid = valid.cpu().numpy()
        for site in SITES:
            raw = info[site]
            cnt = {k: raw[k].cpu().numpy() for k in COUNTS}
            if site not in site_stats:
                shape = cnt['pos'].shape
                site_stats[site] = dict(count={k: np.zeros(shape, dtype=np.int64) for k in COUNTS}, tokens=0,
                                        joint={pair: np.zeros(9, dtype=np.int64) for pair in combinations(range(shape[0]), 2)},
                                        theta=raw['theta'].cpu().tolist(), window=raw['window'].cpu().tolist())
            totals = site_stats[site]
            totals['tokens'] += int(raw['denominator'])
            for k in COUNTS:
                totals['count'][k] += cnt[k]
            # Pool valid token×channel pairs at fixed time slots. This is a plug-in marginal diagnostic.
            codes = raw['codes'].to(dtype=torch.int8, device='cpu').numpy()[:, host_valid, :] + 1
            for (i, j), table in totals['joint'].items():
                table += np.bincount((3 * codes[i] + codes[j]).ravel(), minlength=9)
    results = {}
    for site, totals in site_stats.items():
        cnt = totals['count']
        tokens = totals['tokens']
        steps, width = cnt['pos'].shape
        denominator = tokens * width
        if denominator != int(split.mask.sum()) * width:
            raise AssertionError(f'{site} effective-element denominator mismatch')
        if not np.array_equal(cnt['pos'] + cnt['neg'], cnt['event']):
            raise AssertionError(f'{site} mutually exclusive tail counts do not sum to event counts')
        mode = getattr(model, site).mode
        step_stats = []
        for t in range(steps):
            counts = {k: int(cnt[k][t].sum()) for k in COUNTS}
            negative, positive = counts['neg'], counts['pos']
            event = counts['event']
            symbols = [negative if mode == 'signed' else 0, denominator - event,
                       positive if mode == 'signed' else event]
            step_stats.append(dict(counts, zeros=denominator-event, denominator=denominator,
                                   rate=event/denominator, negative_fraction=(negative/event if event else None),
                                   symbol_counts=symbols, entropy_bits=entropy(symbols),
                                   positive_channels=int(np.count_nonzero(cnt['pos'][t])),
                                   negative_channels=int(np.count_nonzero(cnt['neg'][t])),
                                   channel_rate_quantiles={name: np.quantile(cnt[name][t]/tokens, [0., .1, .5, .9, 1.]).tolist()
                                                           for name in ('pos', 'neg', 'event')}))
        across = []
        for (i, j), table in totals['joint'].items():
            joint = table.reshape(3, 3)
            if not np.array_equal(joint.sum(1), step_stats[i]['symbol_counts']) or not np.array_equal(joint.sum(0), step_stats[j]['symbol_counts']):
                raise AssertionError(f'{site} joint marginal counts do not match')
            h_joint = entropy(table.tolist())
            across.append({'time_pair': [i, j], 'counts': joint.tolist(), 'n': denominator,
                           'joint_entropy_bits': h_joint,
                           'mutual_info_bits': max(0., step_stats[i]['entropy_bits'] + step_stats[j]['entropy_bits'] - h_joint),
                           'repeated_fraction': int(np.trace(joint))/denominator})
        results[site] = dict(steps=step_stats, pairs=across, valid_tokens=tokens, width=width,
                             channel_counts={k: v.tolist() for k, v in cnt.items()},
                             theta=totals['theta'], window=totals['window'], mode=mode)
    return dict(correct=correct, n=n, nll=nll/n, sites=results)


def exposure_checks(audits, *, baseline, majority_correct, check_learning=True):
    """Apply prescribed inclusive cutoffs to integer counts for one paired seed."""
    checks = []
    n_classes = {a['params'] for a in audits.values()}
    if len(n_classes) != 1:
        checks.append('Arm parameter counts differ')
    for site in SITES:
        all_steps = [a['sites'][site]['steps'] for a in audits.values()]
        if len({len(x) for x in all_steps}) != 1:
            checks.append(f'{site}: number of slots differs')
            continue
        for t in range(len(all_steps[0])):
            rates = []
            denoms = set()
            for arm, audit in audits.items():
                details = audit['sites'][site]
                row = details['steps'][t]
                dn, ne, pos, neg = (row[x] for x in ('denominator', 'event', 'pos', 'neg'))
                denoms.add(dn)
                r = Fraction(ne, dn)
                rates.append(r)
                if not Fraction(17, 100) <= r <= Fraction(23, 100):
                    checks.append(f'{arm}/{site}[{t}] activity={float(r):.4f} outside [0.17,0.23]')
                if details['mode'] != 'binary' and (min(pos, neg)*200 < dn or not ne or not ne <= 10*neg <= 9*ne):
                    checks.append(f'{arm}/{site}[{t}] dual-tail exposure insufficient (pos={pos}, neg={neg}, n={dn})')
            if len(denoms) != 1:
                checks.append(f'{site}[{t}] denominators differ by arm')
            if max(rates) - min(rates) > Fraction(3, 100):
                checks.append(f'{site}[{t}] max activity gap={float(max(rates)-min(rates)):.4f} > 0.03')
    ref = audits[baseline]
    if check_learning and 20 * (ref['correct'] - majority_correct) < ref['n']:
        checks.append(f'{baseline} validation accuracy does not exceed majority by 5 pp')
    return checks
