"""Deterministic A2 episodes and exact integer-numerator geometry bookkeeping."""

from hashlib import sha256

import numpy as np


ENCODINGS = ('binary', 'ternary', 'unsigned')
GEOMETRIES = ('low0', 'mixed4')
ORDERS = ('early', 'late')


def _rng(seed, n, h, stream):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, n, h, stream])))


def _key(positive, negative):
    key = np.zeros(64, dtype=np.int8)
    key[positive] = 1
    key[negative] = -1
    return key


def episode(n, h, seed=20262021, max_attempts=10000):
    """Generate both geometry variants from the three fixed per-episode RNGs."""
    if n not in (8, 32, 128) or not 0 <= h <= 2047:
        raise ValueError(f'Unknown A2 episode {n=}, {h=}')
    m = n // 2
    geom, labels, order = (_rng(seed, n, h, stream) for stream in range(3))
    same = np.zeros(m, dtype=bool)
    same[geom.permutation(m)[:m // 2]] = True
    low = np.empty((n, 64), dtype=np.int8)
    high = np.empty_like(low)
    attempts = np.empty(m, dtype='<u2')
    seen_low, seen_high = set(), set()
    for i in range(m):
        for attempt in range(1, max_attempts + 1):
            coordinates = geom.permutation(64)[:16]
            a, b = coordinates[:8], coordinates[8:]
            old = _key(a[:4], a[4:])
            r_low = _key(b[:4], b[4:])
            p, q = (a[:2], a[4:6]) if same[i] else (a[4:6], a[:2])
            r_high = _key(np.r_[p, b[2:4]], np.r_[q, b[6:]])
            o, l, r = (k.tobytes() for k in (old, r_low, r_high))
            if o == l or o == r or {o, l} & seen_low or {o, r} & seen_high:
                continue
            seen_low.update((o, l))
            seen_high.update((o, r))
            low[i], low[m + i] = old, r_low
            high[i], high[m + i] = old, r_high
            attempts[i] = attempt
            break
        else:
            raise ValueError(f'A2 generator exhausted {max_attempts} attempts: {n=}, {h=}, pair={i}')
    initial = labels.integers(0, 16, size=n, dtype=np.int64)
    offsets = labels.integers(1, 16, size=m, dtype=np.int64)
    rewritten = (initial[m:] + offsets) % 16
    target = np.r_[initial[:m], rewritten]
    r0, o0, r1 = (order.permutation(m).astype('<i2') for _ in range(3))
    late = np.r_[m + r0, o0, m + r1].astype('<i2')
    early = np.r_[m + r0, m + r1, o0].astype('<i2')
    return {
        'id': np.array(h, dtype='<i4'), 'same': same, 'attempts': attempts,
        'keys_low0': low, 'keys_mixed4': high, 'initial': initial.astype('u1'),
        'offsets': offsets.astype('u1'), 'rewritten': rewritten.astype('u1'), 'target': target.astype('u1'),
        'perm_r0': r0, 'perm_o0': o0, 'perm_r1': r1,
        'ids_early': early, 'ids_late': late,
        'labels_early': np.r_[initial[m + r0], rewritten[r1], initial[o0]].astype('u1'),
        'labels_late': np.r_[initial[m + r0], initial[o0], rewritten[r1]].astype('u1'),
    }


def generate(n, episode_ids, seed, max_attempts=10000):
    rows = [episode(n, int(h), seed, max_attempts) for h in episode_ids]
    arrays = {field: np.stack([row[field] for row in rows]) for field in rows[0]}
    arrays['logical_id'] = np.arange(n, dtype='<i2')
    arrays['group'] = (arrays['logical_id'] >= n // 2).astype('u1')
    arrays['pair_id'] = (arrays['logical_id'] % (n // 2)).astype('<i2')
    return arrays


def validate(arrays, n):
    """Validate both unfiltered raw geometries and exact logical write histories."""
    m = n // 2
    batch = len(arrays['id'])
    low, high = (arrays[f'keys_{g}'] for g in GEOMETRIES)
    initial, target, offsets = (arrays[key] for key in ('initial', 'target', 'offsets'))
    idx = np.arange(batch)[:, None]
    ids = np.arange(m)

    def require(condition, message):
        if not condition:
            raise ValueError(f'A2 episode validation N={n}: {message}')

    require(np.unique(arrays['id']).size == batch, 'duplicate episode ID')
    for x in (low, high):
        require(x.shape == (batch, n, 64) and np.all(np.isin(x, (-1, 0, 1))), 'raw keys')
        require(np.all((x == 1).sum(axis=-1) == 4) and np.all((x == -1).sum(axis=-1) == 4), 'sign counts')
        flat = x.reshape(-1, 64).view('V64').reshape(batch, n)
        ordered = np.sort(flat, axis=1)
        require(not (ordered[:, 1:] == ordered[:, :-1]).any(), 'duplicate raw key')
    require(np.array_equal(low[:, :m], high[:, :m]), 'shared O keys')
    require(np.array_equal(arrays['logical_id'], np.arange(n)), 'logical IDs')
    require(np.array_equal(arrays['pair_id'], np.tile(ids, 2)), 'pair IDs')
    require(np.array_equal(arrays['group'], np.repeat([0, 1], m)), 'group sizes/order')
    require(np.all(arrays['same'].sum(axis=1) == m // 2), 'pair sign balance')
    require(np.all(initial < 16) and np.all((1 <= offsets) & (offsets < 16)), 'label ranges')
    require(np.array_equal(target[:, :m], initial[:, :m]), 'old targets')
    require(np.array_equal(target[:, m:], (initial[:, m:] + offsets) % 16), 'rewrite targets')
    require(np.array_equal(target[:, m:], arrays['rewritten']), 'rewrite labels')
    require(np.all(target[:, m:] != initial[:, m:]), 'rewrite must change label')
    orders = {block: arrays[f'perm_{block}'] for block in ('r0', 'o0', 'r1')}
    for perm in orders.values():
        require(np.all(np.sort(perm, axis=1) == ids), 'block permutation')
    by_block = {'r0': m + orders['r0'], 'o0': orders['o0'], 'r1': m + orders['r1']}
    label_block = {'r0': initial[idx, by_block['r0']], 'o0': initial[idx, by_block['o0']],
                   'r1': target[idx, by_block['r1']]}
    for order, blocks in [('early', ('r0', 'r1', 'o0')), ('late', ('r0', 'o0', 'r1'))]:
        w, labels = (arrays[f'{key}_{order}'] for key in ('ids', 'labels'))
        require(np.array_equal(w, np.concatenate([by_block[k] for k in blocks], axis=1)), 'event order and IDs')
        require(np.array_equal(labels, np.concatenate([label_block[k] for k in blocks], axis=1)), 'event values')
        observed = np.full((batch, n), 255, dtype='u1')
        for step in range(w.shape[1]):
            observed[idx[:, 0], w[:, step]] = labels[:, step]
        require(np.array_equal(observed, target), 'last target')


def gram8(keys, encoding):
    """Return exact 8rho. FP64 BLAS adds/multiplies small integers exactly."""
    if encoding == 'binary':
        x = (keys > 0).astype(np.float64)
    elif encoding == 'ternary':
        x = keys.astype(np.float64)
    elif encoding == 'unsigned':
        x = (keys != 0).astype(np.float64)
    else:
        raise ValueError(encoding)
    product = x @ x.swapaxes(1, 2)
    return product.astype(np.int8) * (2 if encoding == 'binary' else 1)


def geometry(gram, geometry_name, encoding, same):
    """Histograms per episode of signed and absolute similarities of unordered pairs."""
    batch, n, _ = gram.shape
    m = n // 2
    pairs = gram[:, np.arange(m), m + np.arange(m)]
    wanted = 0 if geometry_name == 'low0' else np.where(
        same, 4, {'binary': 0, 'ternary': -4, 'unsigned': 4}[encoding])
    if not (np.all(pairs == wanted) and np.all(np.diagonal(gram, axis1=1, axis2=2) == 8)):
        raise ValueError(f'Invalid specified-pair geometry: {n=}, {geometry_name=}, {encoding=}')
    i, j = np.triu_indices(n, k=1)
    unordered = gram[:, i, j]

    def hist(values, start, width):
        bins = values.astype(np.int32) + start + width * np.arange(batch, dtype=np.int32)[:, None]
        return np.bincount(bins.ravel(), minlength=batch * width).reshape(batch, width).astype('<u2')

    return {
        'all_signed': hist(unordered, 8, 17), 'all_absolute': hist(abs(unordered), 0, 9),
        'paired_signed': hist(pairs, 8, 17), 'paired_absolute': hist(abs(pairs), 0, 9),
    }


def input_fingerprint(keys, ids, labels, target):
    """Fingerprint common inputs including queries and implicit one-hot write values."""
    digest = sha256()
    for array in (keys, ids, np.eye(16, dtype='<f8')[labels], keys, target):
        digest.update(str((array.dtype.str, array.shape)).encode('ascii') + b'\0')
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()
