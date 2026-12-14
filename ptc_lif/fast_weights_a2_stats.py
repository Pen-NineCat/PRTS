"""A2 episode-weighted statistics; all rate estimates are fractions unless marked pp."""

import numpy as np


CELLS = tuple(f'{e}_{r}' for e in ('binary', 'ternary', 'unsigned') for r in ('add', 'delta'))
RATE_COUNTS = {
    'r_success': 'r_success_count', 'r_top1': 'r_top1_count',
    'r_new_old_tie': 'r_new_old_tie_count', 'o_top1': 'o_top1_count',
    'o_margin_le_eps': 'o_margin_le_eps_count', 'o_pre_top1': 'o_pre_top1_count',
}
DIRECT = ('o_margin_mean', 'o_margin_p10', 'r_new_old_mean', 'o_se', 'o_bias', 'o_centered',
          'r_se', 'r_bias', 'r_centered', 'o_pre_margin_mean', 'o_delta_top1', 'o_delta_margin')
INTERACTION = ('r_success', 'o_top1', 'o_se', 'r_se')
POSITION = ('r_success', 'o_top1', 'o_margin_mean')
BUCKETS = ('partner_negative', 'partner_zero', 'partner_positive', 'other_negative', 'other_zero',
           'other_positive', 'partner_same', 'partner_opposed')
PROBE_METRICS = ('readout_delta_l2', 'squared_error_delta', 'margin_delta')


def config_id(config):
    n, geometry, order, eta = config
    return f'n{n}-{geometry}-{order}-eta{eta:g}'


def cell_id(config, cell):
    return f'{config_id((*config[:3], 1.0) if cell.endswith("_add") else config)}-{cell}'


def normalized(artifact, n):
    """Check denominators and return one value per episode per reported estimand."""
    m = n // 2
    for grp in ('o', 'r'):
        if not np.all(artifact[f'{grp}_n'] == m):
            raise ValueError('Missing logical queries in official cell')
        if not np.allclose(artifact[f'{grp}_se'], artifact[f'{grp}_bias'] + artifact[f'{grp}_centered'],
                           atol=1e-10, rtol=0):
            raise ValueError('Invalid squared error decomposition')
    vectors = {k: artifact[k] for k in DIRECT if k in artifact}
    for output, numerator in RATE_COUNTS.items():
        if numerator in artifact:
            count = artifact[numerator]
            if np.any((count < 0) | (count > m)):
                raise ValueError(f'Invalid count: {numerator}')
            vectors[output] = count / artifact[f'{output[0]}_n']
    if 'o_delta_top1' in artifact and not np.allclose(vectors['o_delta_top1'],
                                                     vectors['o_top1'] - vectors['o_pre_top1'],
                                                     atol=1e-10, rtol=0):
        raise ValueError('Invalid top-1 rewrite-block delta')
    if 'o_delta_margin' in artifact and not np.allclose(vectors['o_delta_margin'],
                                                        vectors['o_margin_mean'] - vectors['o_pre_margin_mean'],
                                                        atol=1e-10, rtol=0):
        raise ValueError('Invalid margin rewrite-block delta')
    return vectors


def bootstrap(vectors, n, spec, check=lambda: None, *, independent=False):
    """Accumulate each identical resampling row as multiplicities without retaining indices."""
    episodes, cols = vectors.shape
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([spec['seed'], n])))
    result = np.empty((spec['replicates'], cols), dtype=np.float64)
    stride = 113 if independent else 256  # consume the same integer sequence in different blocks
    for start in range(0, len(result), stride):
        size = min(stride, len(result) - start)
        idx = rng.integers(0, episodes, size=(size, episodes), dtype=np.int64)
        if independent:
            multiplicities = np.vstack([np.bincount(row, minlength=episodes) for row in idx])
        else:
            offsets = np.arange(size, dtype=np.int64)[:, None] * episodes
            multiplicities = np.bincount((idx + offsets).ravel(), minlength=size * episodes).reshape(size, episodes)
        result[start:start + size] = multiplicities.astype(np.float64) @ vectors / episodes
        check()
    return result


def statistical_summary(cfg, artifacts, check=lambda: None, *, independent=False):
    """Summarize frozen cells and paired contrasts from the episode artifacts.

    In verification, independently accumulate base-cell resample means and form
    contrasts by a linear combination of those means, rather than putting the
    episode-level contrasts through the bootstrap matrix as in the official path.
    """
    configs = [tuple(c) for c in cfg['configs']]
    main = tuple(cfg['main'])
    spec = cfg['bootstrap']
    result = {'cells': {}, 'interactions': {}, 'position_controls': {},
              'condition_contrasts': {}, 'decision': {}, 'bootstrap': spec}
    for n in sorted({c[0] for c in configs}):
        selected = [c for c in configs if c[0] == n]
        base, measures, requests = {}, {}, []
        for config in selected:
            cid = config_id(config)
            result['cells'][cid] = {}
            for cell in CELLS:
                uid = cell_id(config, cell)
                if uid not in measures:
                    artifact = artifacts[uid]
                    expected = cfg['generator']['episodes_per_load']
                    if not np.array_equal(artifact['episode_id'], np.arange(expected)):
                        raise ValueError(f'Missing or out-of-order episodes in {uid}')
                    measures[uid] = normalized(artifact, n)
                    required = set(DIRECT) | set(RATE_COUNTS)
                    if config[2] == 'early':
                        required = {k for k in required if not k.startswith(('o_pre_', 'o_delta_'))}
                    if measures[uid].keys() != required or any(a.shape != (expected,) or not np.isfinite(a).all()
                                                               for a in measures[uid].values()):
                        raise ValueError(f'Missing, malformed, or nonfinite episode endpoints in {uid}')
                    base.update(((uid, k), a) for k, a in measures[uid].items())
                dest = result['cells'][cid][cell] = {
                    'artifact': uid, 'episodes': expected, 'queries_per_group': expected * (n // 2), 'metrics': {}}
                for metric in measures[uid]:
                    requests.append((dest['metrics'], metric, ((uid, metric, 1),), None))
            target = result['interactions'][cid] = {}
            for metric in INTERACTION:
                # For squared error, larger is better only after negating it.
                direction = -1 if metric.endswith('_se') else 1
                terms = tuple((cell_id(config, cell), metric, direction * sign) for cell, sign in (
                    ('ternary_delta', 1), ('ternary_add', -1), ('binary_delta', -1), ('binary_add', 1)))
                name = 'neg_' + metric if direction == -1 else metric
                requests.append((target, name, terms, None))
            target = result['position_controls'][cid] = {}
            for rule in ('add', 'delta'):
                for metric in POSITION:
                    terms = ((cell_id(config, f'ternary_{rule}'), metric, 1),
                             (cell_id(config, f'unsigned_{rule}'), metric, -1))
                    requests.append((target, f'{rule}_{metric}', terms, None))
        if n == 32:
            for factor, levels in [('high_minus_low', ('early', 'late')), ('late_minus_early', ('low0', 'mixed4'))]:
                for level in levels:
                    a, b = (((n, 'mixed4', level, 1.), (n, 'low0', level, 1.)) if factor == 'high_minus_low'
                            else ((n, level, 'late', 1.), (n, level, 'early', 1.)))
                    target = result['condition_contrasts'][f'{factor}/{level}'] = {}
                    for cell in CELLS:
                        uid_a, uid_b = cell_id(a, cell), cell_id(b, cell)
                        by_cell = target[cell] = {}
                        for metric in sorted(measures[uid_a].keys() & measures[uid_b].keys()):
                            if metric.startswith(('o_pre_', 'o_delta_')):
                                continue  # these endpoints do not exist in the early arm
                            requests.append((by_cell, metric, ((uid_a, metric, 1), (uid_b, metric, -1)), None))
            for decision in cfg['decisions']:
                metric = decision['metric']
                terms = ((cell_id(main, decision['lhs']), metric, 1), (cell_id(main, decision['rhs']), metric, -1))
                requests.append((result['decision'], decision['id'], terms, decision['threshold_pp']))

        alpha = spec['alpha']
        # Deterministic ordering is important even though terms are independently paired.
        unique = list(dict.fromkeys(terms for _, _, terms, _ in requests))
        if independent:
            base_index = {key: i for i, key in enumerate(base)}
            base_points = {key: float(np.mean(a)) for key, a in base.items()}
            boot = bootstrap(np.column_stack(tuple(base.values())), n, spec, check, independent=True)

            def read(terms):
                samples = sum(sign * boot[:, base_index[uid, k]] for uid, k, sign in terms)
                point = sum(sign * base_points[uid, k] for uid, k, sign in terms)
                return point, samples
        else:
            matrix = np.column_stack([sum(sign * base[uid, k] for uid, k, sign in terms) for terms in unique])
            points = matrix.mean(axis=0)
            boot = bootstrap(matrix, n, spec, check)
            index = {terms: i for i, terms in enumerate(unique)}

            def read(terms):
                i = index[terms]
                return float(points[i]), boot[:, i]

        for target, metric, terms, threshold in requests:
            point, samples = read(terms)
            tail = alpha / (2 if threshold is None else 2 * spec['bonferroni_family'])
            lo, hi = map(float, np.quantile(samples, (tail, 1 - tail), method=spec['quantile_method']))
            if threshold is None:
                target[metric] = {'estimate': point, 'ci95': [lo, hi]}
            else:
                pp_lo, pp_hi = (100 * ci for ci in (lo, hi))
                criterion = ('pass' if pp_lo > threshold else
                             'not_met' if pp_hi <= threshold else 'insufficient_evidence')
                target[metric] = {'estimate_pp': 100 * point, 'bonferroni_ci_pp': [pp_lo, pp_hi],
                                  'threshold_pp': threshold, 'verdict': criterion}
    result['all_three_pass'] = all(row['verdict'] == 'pass' for row in result['decision'].values())
    return result


def summarize_geometry(arrays, n):
    output = {}
    for name, artifact in arrays.items():
        hist = {k: v.sum(axis=0).tolist() for k, v in artifact.items() if k != 'episode_id'}
        for prefix, size in (('all', n * (n - 1) // 2), ('paired', n // 2)):
            signed, absolute = artifact[f'{prefix}_signed'], artifact[f'{prefix}_absolute']
            if (not np.all(signed.sum(axis=1) == size) or not np.array_equal(absolute[:, 0], signed[:, 8])
                or not np.array_equal(absolute[:, 1:], signed[:, 7::-1] + signed[:, 9:])):
                raise ValueError(f'{name}: incomplete or inconsistent {prefix} geometry histogram')
        has_collision = artifact['all_signed'][:, 16] > 0
        output[name] = {
            **hist, 'unordered_collisions': hist['all_signed'][-1],
            'unordered_antiparallel': hist['all_signed'][0], 'paired_collisions': hist['paired_signed'][-1],
            'paired_antiparallel': hist['paired_signed'][0],
            'first_collision_h': int(artifact['episode_id'][has_collision][0]) if has_collision.any() else None,
        }
    return output


def summarize_probe(artifact, n):
    counts, sums = artifact['probe_counts'], artifact['probe_sums']
    if (not np.all(counts[:, :3].sum(axis=1) == 1) or not np.all(counts[:, 3:6].sum(axis=1) == n // 2 - 1)
        or not np.all(counts[:, 6:].sum(axis=1) == 1)
        or np.any(sums[counts == 0] != 0)
        or not np.allclose(sums[:, :3].sum(axis=1), sums[:, 6:].sum(axis=1), rtol=0, atol=1e-10)):
        raise ValueError('Invalid probe bucket or partition')
    return {bucket: {'n': int(count), 'sum': dict(zip(PROBE_METRICS, total.tolist())),
                     'mean': dict(zip(PROBE_METRICS, (total / count).tolist())) if count else None}
            for bucket, count, total in zip(BUCKETS, counts.sum(axis=0), sums.sum(axis=0))}
