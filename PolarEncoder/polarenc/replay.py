"""Fixed-checkpoint sign interventions on an in-memory internal-validation split."""

from collections.abc import Callable

import numpy as np
import torch
from torch.nn import functional as F

SHUFFLE_SEEDS = tuple(range(300, 316))
LOGITS_ATOL, LOGITS_RTOL = 1e-6, 1e-5


class _Stopped(Exception):
    pass


def _poll(should_stop):
    if should_stop():
        raise _Stopped


def _token_order(ids, lengths):
    """Map flattened valid tokens in split order to ascending sample ID/position."""
    order = np.argsort(ids)
    if np.any(ids[order][1:] == ids[order][:-1]):
        raise ValueError('replay sample IDs must be unique')
    offsets = np.r_[0, np.cumsum(lengths)]
    if np.array_equal(order, np.arange(len(ids))):
        return offsets, None
    sorted_starts = np.empty_like(lengths)
    sorted_starts[order] = np.r_[0, np.cumsum(lengths[order])[:-1]]
    indices = np.arange(offsets[-1]) + np.repeat(sorted_starts - offsets[:-1], lengths)
    return offsets, indices


def _permutation_space(codes, should_stop):
    can_shuffle = np.zeros(codes.shape[:2], dtype=bool)
    no_space = []
    positive = negative = 0
    for t, c in np.ndindex(can_shuffle.shape):
        _poll(should_stop)
        vector = codes[t, c]
        pos = int(np.count_nonzero(vector == 1))
        neg = int(np.count_nonzero(vector == -1))
        positive += pos
        negative += neg
        can_shuffle[t, c] = bool(pos and neg)
        if not can_shuffle[t, c]:
            no_space.append(dict(t=t, c=c, positive=pos, negative=neg, symbol_classes=int(bool(pos or neg))))
    return can_shuffle, no_space, positive + negative, negative


def _shuffle_codes(original, output, can_shuffle, k, should_stop):
    """Shuffle each contiguous [valid token] vector independently, in place in output."""
    changes = 0
    for t, c in np.ndindex(can_shuffle.shape):
        _poll(should_stop)
        source, target = original[t, c], output[t, c]
        target[:] = source
        if can_shuffle[t, c]:
            positions = np.flatnonzero(source)
            signs = source[positions]
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([k, t, c])))
            shuffled = rng.permutation(signs)
            target[positions] = shuffled
            changes += int(np.count_nonzero(shuffled != signs))
    return changes


def _host_logits(logits, n):
    if logits.shape != (n, 2):
        raise ValueError('replay expects [B,2] logits')
    result = logits.to(device='cpu', dtype=torch.float64)
    if not torch.isfinite(result).all():
        raise FloatingPointError('nonfinite replay logits')
    return result


def _check_original(logits, expected, path):
    if not torch.allclose(logits, expected, atol=LOGITS_ATOL, rtol=LOGITS_RTOL):
        shift = float((logits - expected).abs().max())
        raise AssertionError(f'{path} original-code replay differs from forward logits (max abs shift {shift:g})')
    if not torch.equal(logits.argmax(-1), expected.argmax(-1)):
        raise AssertionError(f'{path} original-code replay differs from forward predictions')


class _Activity:
    def __init__(self, valid_tokens):
        self.valid_tokens = valid_tokens
        self.counts = None
        self.width = None

    def add(self, spikes, mask):
        counts = spikes[:, mask, :].count_nonzero(dim=(1, 2)).cpu().numpy()
        if self.counts is None:
            self.counts = counts
            self.width = spikes.shape[-1]
        else:
            self.counts += counts

    def report(self, site):
        denominator = self.valid_tokens * self.width
        return dict(site=site, denominator_per_step=denominator, event_count_by_step=self.counts.tolist(),
                    rate_by_step=(self.counts / denominator).tolist())


def _score(logits, labels):
    return dict(correct=int((logits.argmax(-1) == labels).sum()), nll=float(F.cross_entropy(logits, labels)))


def _logits_shift(logits, original):
    shifts = (logits - original).abs()
    return dict(logits_mean_abs_shift=float(shifts.mean()), logits_max_abs_shift=float(shifts.max()))


@torch.no_grad()
def replay_model(model, split, batch_size, device, should_stop: Callable[[], bool] = lambda: False,
                 *, site='embed') -> dict | None:
    """Read only the supplied internal split. Return a JSON-safe report, or None on stop.

    Keep the normal forward batch boundaries for capture and every readout. Only
    the compact int8 [T,C,valid tokens] storage is ordered by sample ID, so even
    an unsorted split does not re-batch the model to run the permutation.
    """
    if site not in ('embed', 'deep'):
        raise ValueError("replay site must be 'embed' or 'deep'")
    if batch_size <= 0:
        raise ValueError('replay batch_size must be positive')
    if should_stop():
        return None
    n = len(split.labels)
    if not n or split.ids.shape != (n,):
        raise ValueError('replay needs a nonempty split with one sample ID per row')
    embed_to_deep, deep_to_logits = getattr(model, 'deep_spikes', None), getattr(model, 'from_deep', None)
    has_deep = callable(embed_to_deep) and callable(deep_to_logits)
    if site == 'deep' and not has_deep:
        raise ValueError('deep replay requires deep_spikes and from_deep')

    masks = split.mask.cpu().numpy()
    lengths = masks.sum(axis=1)
    if np.any(lengths == 0):
        raise ValueError('replay requires a valid token in every sample')
    offsets, remap = _token_order(split.ids.cpu().numpy(), lengths)
    valid_tokens = int(offsets[-1])
    labels = split.labels.cpu()
    other_site = 'deep' if site == 'embed' else 'embed'

    def batches():
        for start in range(0, n, batch_size):
            _poll(should_stop)
            end = min(start + batch_size, n)
            rows = slice(start, end)
            tokens = slice(offsets[start], offsets[end])
            yield rows, masks[rows], split.mask[rows].to(device), tokens if remap is None else remap[tokens]

    def capture():
        normal = []
        original = dtype = None
        upstream = _Activity(valid_tokens) if site == 'deep' else None
        for rows, _, mask, tokens in batches():
            ids = split.tokens[rows].to(device)
            normal.append(_host_logits(model(ids, mask)[0], len(ids)))
            _poll(should_stop)
            spikes = model.embed_spikes(ids, mask)
            if upstream is not None:
                _poll(should_stop)
                upstream.add(spikes, mask)
                _poll(should_stop)
                spikes = embed_to_deep(spikes, mask)
            _poll(should_stop)
            packed = spikes[:, mask, :]
            if not ((packed == -1) | (packed == 0) | (packed == 1)).all():
                raise ValueError(f'{site} replay requires ternary codes')
            if original is None:
                dtype = spikes.dtype
                original = np.empty((spikes.shape[0], spikes.shape[-1], valid_tokens), dtype=np.int8)
            original[:, :, tokens] = packed.transpose(1, 2).to(device='cpu', dtype=torch.int8).numpy()
        return original, dtype, torch.cat(normal), upstream.report('embed') if upstream is not None else None

    def predict(codes, dtype, *, check_against=None):
        logits = []
        downstream = _Activity(valid_tokens) if site == 'embed' and has_deep else None
        for rows, host_mask, mask, tokens in batches():
            padded = np.zeros((codes.shape[0], *host_mask.shape, codes.shape[1]), dtype=np.int8)
            padded[:, host_mask, :] = codes[:, :, tokens].transpose(0, 2, 1)
            spikes = torch.from_numpy(padded).to(device=device, dtype=dtype)
            _poll(should_stop)
            if site == 'deep':
                result = deep_to_logits(spikes, mask)
            elif downstream is None:
                result = model.from_embed(spikes, mask)
            else:
                # The same decomposition as from_embed, with no second deep
                # forward needed to measure activity under each intervention.
                if check_against is not None:
                    direct = _host_logits(model.from_embed(spikes, mask), len(mask))
                    _check_original(direct, check_against[rows], 'from_embed')
                    _poll(should_stop)
                deep = embed_to_deep(spikes, mask)
                _poll(should_stop)
                downstream.add(deep, mask)
                _poll(should_stop)
                result = deep_to_logits(deep, mask)
            host = _host_logits(result, len(mask))
            if check_against is not None:
                _check_original(host, check_against[rows], site)
            logits.append(host)
        activity = downstream.report(other_site) if downstream is not None else upstream_activity
        return torch.cat(logits), activity

    was_training = model.training
    model.eval()
    try:
        original, dtype, forward, upstream_activity = capture()
        baseline, baseline_activity = predict(original, dtype, check_against=forward)
        _poll(should_stop)
        baseline_score = _score(baseline, labels)
        can_shuffle, no_space, nonzero, negative = _permutation_space(original, should_stop)
        _poll(should_stop)
        working = np.empty_like(original)

        def effect(changed_signs):
            logits, other = predict(working, dtype)
            _poll(should_stop)
            score = _score(logits, labels)
            flips = int((logits.argmax(-1) != baseline.argmax(-1)).sum())
            out = dict(**score, **_logits_shift(logits, baseline),
                       delta_correct=score['correct'] - baseline_score['correct'],
                       delta_nll=score['nll'] - baseline_score['nll'],
                       prediction_flips=flips, prediction_flip_rate=flips / n,
                       changed_signs=changed_signs, changed_sign_rate=changed_signs / nonzero if nonzero else None)
            if other is not None:
                out['other_site_activity'] = dict(other, delta_rate_by_step=[
                    a - b for a, b in zip(other['rate_by_step'], baseline_activity['rate_by_step'], strict=True)])
            return out

        _poll(should_stop)
        np.abs(original, out=working)
        fold = effect(negative)
        shuffles = []
        for k in SHUFFLE_SEEDS:
            _poll(should_stop)
            changes = _shuffle_codes(original, working, can_shuffle, k, should_stop)
            shuffles.append(dict(seed=k, **effect(changes)))
        _poll(should_stop)
        ranges = {}
        for key in fold:
            if key != 'other_site_activity':
                values = [rep[key] for rep in shuffles if rep[key] is not None]
                ranges[key] = [min(values), max(values)] if values else None
        if baseline_activity is not None:
            baseline_score['other_site_activity'] = baseline_activity
        report = dict(site=site, n=n, valid_tokens=valid_tokens, nonzero_codes=nonzero,
                      original=baseline_score,
                      original_match=dict(**_logits_shift(baseline, forward), atol=LOGITS_ATOL, rtol=LOGITS_RTOL),
                      fold=fold, shuffles=shuffles, shuffle_ranges=ranges, no_permutation_space=no_space)
        _poll(should_stop)
        return report
    except _Stopped:
        return None
    finally:
        model.train(was_training)
