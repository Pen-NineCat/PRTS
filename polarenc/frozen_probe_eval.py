"""Read-only external evaluation for the frozen-code probe.

Callers must verify the frozen probe and its internal gates before calling
``load_imdb``. This module does not discover data, open checkpoints, train, or
write results; loading and scoring return ``None`` on cooperative interruption.
"""

from __future__ import annotations

import hashlib
import math
import re
import statistics
import tarfile
from collections.abc import Callable, Mapping
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import MAX_LEN, UNK_ID, DataSplit, encode_tokens, normalize

IMDB_ARCHIVE_NAME = 'aclImdb_v1.tar.gz'
IMDB_ARCHIVE_MD5 = '7c2ac02c03563afcf9b574c7e56c153a'
IMDB_PER_LABEL = 12_500
PROBE_N_SEEDS = 10
ARMS = ('signed', 'abs', 'mb')
DELTA_PP = 0.5
T95_DF9 = 2.2621571628540993
ACCURACY_FLOOR = 0.60

_LABELS = {'neg': 0, 'pos': 1}
_MEMBER = re.compile(r'aclImdb/test/(neg|pos)/(0|[1-9][0-9]{0,4})_(?:[1-9]|10)\.txt')
_BR = re.compile(r'<br\s*/?\s*>', re.IGNORECASE)
_BLOCK_SIZE = 1024 * 1024


def _never_stop() -> bool:
    return False


def _input_diagnostics(split: DataSplit) -> dict:
    lengths = split.mask.sum(dim=1)
    histogram = torch.bincount(lengths).tolist()
    valid = int(lengths.sum())
    unknown_per_row = ((split.tokens == UNK_ID) & split.mask).sum(dim=1)
    unknown = int(unknown_per_row.sum())
    return {
        'length': {
            'min': int(lengths.min()), 'max': int(lengths.max()),
            'mean': valid / len(lengths),
            'histogram': {str(length): count for length, count in enumerate(histogram) if count},
        },
        'valid_tokens': valid,
        'pad_tokens': split.mask.numel() - valid,
        'unknown_tokens': unknown,
        'unknown_token_rate': unknown / valid,
        'rows_with_unknown': int((unknown_per_row > 0).sum()),
        'all_unknown_rows': int((unknown_per_row == lengths).sum()),
    }


def load_imdb(
    archive: Path, vocab: Mapping[str, int], *, should_stop: Callable[[], bool] = _never_stop,
) -> tuple[DataSplit, dict] | None:
    """Verify and encode all 25,000 ACL IMDb v1.0 test reviews, without extraction.

    A path's label directory supplies the only label (neg=0, pos=1). For the
    basename ``<index>_<rating>.txt``, the ID is ``label * 12500 + index`` and
    rows are ordered by ascending ID, independent of member order or rating.
    Every review is retained; only tokens beyond the first 64 are truncated.
    Non-test members are never decoded. No partial split is returned on stop.
    """
    if should_stop():
        return None
    archive = Path(archive)
    md5 = hashlib.md5(usedforsecurity=False)  # Official release identity, not an adversarial hash.
    sha256 = hashlib.sha256()
    rows: dict[int, tuple[list[int], list[bool]]] = {}
    names: set[str] = set()
    counts = [0, 0]
    raw_tokens = truncated_tokens = truncated_rows = empty_rows = 0
    with archive.open('rb') as handle:
        while True:
            if should_stop():
                return None
            block = handle.read(_BLOCK_SIZE)
            if not block:
                break
            md5.update(block)
            sha256.update(block)
        if should_stop():
            return None
        if md5.hexdigest() != IMDB_ARCHIVE_MD5:
            raise ValueError(f'ACL IMDb archive MD5 mismatch: expected official {IMDB_ARCHIVE_NAME}')

        # Reuse the verified handle; stream tar entries and only open recognized payloads.
        handle.seek(0)
        with tarfile.open(fileobj=handle, mode='r|gz') as package:
            for member in package:
                if should_stop():
                    return None
                if member.name in names:
                    raise ValueError(f'Duplicate ACL IMDb archive member: {member.name!r}')
                names.add(member.name)
                match = _MEMBER.fullmatch(member.name)
                if match is None:
                    continue
                if not member.isfile():
                    raise ValueError(f'ACL IMDb test member is not a regular file: {member.name!r}')
                label = _LABELS[match[1]]
                index = int(match[2])
                if index >= IMDB_PER_LABEL:
                    raise ValueError(f'ACL IMDb test index out of range: {member.name!r}')
                item_id = label * IMDB_PER_LABEL + index
                if item_id in rows:
                    raise ValueError(f'Duplicate ACL IMDb test ID {item_id}: {member.name!r}')
                with package.extractfile(member) as review:
                    try:
                        text = review.read().decode('utf-8')
                    except UnicodeDecodeError as exc:
                        raise ValueError(f'Invalid UTF-8 in ACL IMDb test member: {member.name!r}') from exc
                tokens = normalize(_BR.sub(' ', text))
                raw_length = len(tokens)
                raw_tokens += raw_length
                truncated_tokens += max(0, raw_length - MAX_LEN)
                truncated_rows += raw_length > MAX_LEN
                empty_rows += raw_length == 0
                rows[item_id] = encode_tokens(tokens, vocab, max_len=MAX_LEN)
                counts[label] += 1
    if should_stop():
        return None
    if counts != [IMDB_PER_LABEL, IMDB_PER_LABEL]:
        raise ValueError(f'Expected {IMDB_PER_LABEL:,} ACL IMDb test files per label; got neg={counts[0]}, pos={counts[1]}')
    n = len(rows)
    token_rows, masks = zip(*(rows[i] for i in range(n)), strict=True)
    split = DataSplit(
        ids=torch.arange(n, dtype=torch.long, device='cpu'),
        tokens=torch.tensor(token_rows, dtype=torch.long, device='cpu'),
        mask=torch.tensor(masks, dtype=torch.bool, device='cpu'),
        labels=torch.arange(n, dtype=torch.long, device='cpu') // IMDB_PER_LABEL,
    )
    effective = _input_diagnostics(split)
    metadata = {
        'dataset': 'Stanford Large Movie Review Dataset v1.0',
        'archive': IMDB_ARCHIVE_NAME,
        'archive_md5': md5.hexdigest(),
        'archive_sha256': sha256.hexdigest(),
        'member_pattern': _MEMBER.pattern,
        'id_mapping': f'label * {IMDB_PER_LABEL} + numeric filename index; ascending ID; neg=0, pos=1',
        'encoding': 'UTF-8; replace BR tags with spaces; normalize; truncate right; pad right; empty to a valid UNK',
        'max_len': MAX_LEN,
        'n': n,
        'label_counts': dict(zip(('0', '1'), counts, strict=True)),
        'raw_tokens': raw_tokens,
        'truncated_tokens': truncated_tokens,
        'truncated_rows': truncated_rows,
        'empty_rows': empty_rows,
        'oov_tokens': effective['unknown_tokens'] - empty_rows,
        **effective,
    }
    return None if should_stop() else (split, metadata)


def _panel(split: DataSplit) -> tuple[list[int], list[int]]:
    n = split.ids.numel()
    if (not n or split.ids.shape != (n,) or split.labels.shape != (n,)
            or split.tokens.ndim != 2 or len(split.tokens) != n
            or split.mask.shape != split.tokens.shape or split.mask.dtype != torch.bool):
        raise ValueError('Expected a nonempty DataSplit with aligned ids, labels, tokens and masks')
    ids, labels = split.ids.tolist(), split.labels.tolist()
    if any(type(i) is not int for i in ids) or len(set(ids)) != n:
        raise ValueError('DataSplit IDs must be unique integers')
    if any(type(label) is not int or label not in (0, 1) for label in labels):
        raise ValueError('DataSplit labels must be binary integers')
    if not bool(split.mask.any(dim=1).all()):
        raise ValueError('Expected at least one valid token per DataSplit row')
    return ids, labels


@torch.inference_mode()
def score_model(
    model: Callable[[Tensor, Tensor], Tensor | tuple[Tensor, object]],
    split: DataSplit, batch_size: int, device: torch.device | str,
    should_stop: Callable[[], bool] = _never_stop,
) -> dict | None:
    """Score an already placed model on all rows in split order, using eval mode.

    Returns n, correct, accuracy (fraction), nll (mean cross-entropy), and three
    aligned lists: ids, predictions (0/1), and correctness (bool). No logits or
    partial result are retained. The model may return logits or (logits, aux).
    """
    if should_stop():
        return None
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    ids, labels = _panel(split)
    if isinstance(model, nn.Module):
        model.eval()
    predictions: list[int] = []
    losses: list[float] = []
    n = len(ids)
    for start in range(0, n, batch_size):
        if should_stop():
            return None
        batch = slice(start, min(start + batch_size, n))
        output = model(split.tokens[batch].to(device), split.mask[batch].to(device))
        logits = output[0] if isinstance(output, tuple) and output else output
        if (not isinstance(logits, Tensor) or not logits.is_floating_point()
                or logits.shape != (batch.stop - batch.start, 2)):
            raise ValueError('Expected two floating-point logits per evaluation item')
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError('Nonfinite evaluation logits')
        targets = split.labels[batch].to(device=device, dtype=torch.long)
        batch_losses = F.cross_entropy(logits.to(torch.float64), targets, reduction='none')
        if not bool(torch.isfinite(batch_losses).all()):
            raise FloatingPointError('Nonfinite evaluation NLL')
        predictions.extend(logits.argmax(dim=1).tolist())
        losses.extend(batch_losses.tolist())
    if should_stop():
        return None
    correctness = [p == y for p, y in zip(predictions, labels, strict=True)]
    correct = sum(correctness)
    # Scale before summation so even finite extreme logits cannot overflow total NLL.
    largest_loss = max(losses)
    nll = largest_loss * (math.fsum(x / largest_loss for x in losses) / n) if largest_loss else 0.0
    return {'n': n, 'correct': correct, 'accuracy': correct / n, 'nll': nll,
            'ids': ids, 'predictions': predictions, 'correctness': correctness}


def _decision(ci95_pp: list[float]) -> str:
    lo, hi = ci95_pp
    if lo > DELTA_PP:
        return 'practical_advantage'
    if hi < -DELTA_PP:
        return 'reverse_advantage'
    if lo > -DELTA_PP and hi < DELTA_PP:
        return 'approximately_equivalent'
    return 'inconclusive'


def _contrast(per_seed: dict, paired: dict, lhs: str, rhs: str, n: int, *, primary: bool) -> dict:
    diffs = []
    discordance = {}
    for seed, arms in per_seed.items():
        a, b = arms[lhs]['correct'], arms[rhs]['correct']
        both = sum(x and y for x, y in zip(paired[seed][lhs], paired[seed][rhs], strict=True))
        discordance[seed] = {'lhs_only': a - both, 'rhs_only': b - both,
                             'both_correct': both, 'both_wrong': n - a - b + both}
        diffs.append(100 * (a - b) / n)
    mean, sd = statistics.mean(diffs), statistics.stdev(diffs)
    half_width = T95_DF9 * sd / math.sqrt(PROBE_N_SEEDS)
    ci = [mean - half_width, mean + half_width]
    result = {'lhs': lhs, 'rhs': rhs, 'role': 'primary' if primary else 'pointwise_descriptive',
              'differences_pp': diffs, 'mean_pp': mean, 'sample_sd_pp': sd, 'ci95_pp': ci,
              'discordance_by_seed': discordance}
    if primary:
        result['interval_decision'] = _decision(ci)
    return result


def _check_cell(cell: dict, ids: list[int], labels: list[int], seed: int, arm: str) -> tuple[dict, list[bool]]:
    n = len(ids)
    prefix = f'Seed {seed}, arm {arm}'
    if not isinstance(cell, dict) or type(cell.get('n')) is not int or cell['n'] != n:
        raise ValueError(f'{prefix}: evaluation count does not match the DataSplit')
    cell_ids = cell.get('ids')
    if (not isinstance(cell_ids, list) or any(type(i) is not int for i in cell_ids)
            or cell_ids != ids):
        raise ValueError(f'{prefix}: evaluation IDs must match the DataSplit in order')
    predictions = cell.get('predictions')
    if (not isinstance(predictions, list) or len(predictions) != n
            or any(type(p) is not int or p not in (0, 1) for p in predictions)):
        raise ValueError(f'{prefix}: expected one binary prediction per DataSplit row')
    correctness = [p == y for p, y in zip(predictions, labels, strict=True)]
    recorded = cell.get('correctness')
    if (not isinstance(recorded, list) or any(type(x) is not bool for x in recorded)
            or recorded != correctness):
        raise ValueError(f'{prefix}: per-item correctness disagrees with predictions and DataSplit labels')
    correct = sum(correctness)
    if type(cell.get('correct')) is not int or cell['correct'] != correct:
        raise ValueError(f'{prefix}: correct count disagrees with per-item correctness')
    nll, accuracy = cell.get('nll'), cell.get('accuracy')
    if (type(accuracy) not in (float, int) or accuracy != correct / n
            or type(nll) not in (float, int) or not math.isfinite(nll) or nll < 0):
        raise ValueError(f'{prefix}: invalid accuracy or NLL')
    correct_pos = sum(ok and label == 1 for ok, label in zip(correctness, labels, strict=True))
    return {'correct': correct, 'accuracy': accuracy, 'nll': nll,
            'correct_by_label': {'0': correct - correct_pos, '1': correct_pos}}, correctness


def summarize_probe(cells: dict[int, dict[str, dict]], split: DataSplit) -> dict:
    """Compare all three arms over the full supplied panel and ten paired seeds.

    Seed identities and panel provenance are checked by orchestration; the
    official panel must be passed directly from ``load_imdb``. Every score must
    match its IDs in order. Intervals are across paired seed differences, with
    the review panel held fixed (not review sampling uncertainty). Statistical
    decisions are separate from accuracy adequacy; below 60% mean accuracy for
    signed or mb the interval is reported but does not qualify for interpretation.
    """
    if (not isinstance(cells, dict) or len(cells) != PROBE_N_SEEDS
            or any(type(seed) is not int for seed in cells)):
        raise ValueError(f'Expected exactly {PROBE_N_SEEDS} integer-keyed paired seeds')
    ids, labels = _panel(split)
    n, seeds = len(ids), sorted(cells)
    per_seed: dict[str, dict] = {}
    paired: dict[str, dict] = {}
    for seed in seeds:
        if not isinstance(cells[seed], dict) or cells[seed].keys() != set(ARMS):
            raise ValueError(f'Seed {seed}: expected exactly signed, abs and mb arms')
        seed_key = str(seed)
        per_seed[seed_key] = {}
        paired[seed_key] = {}
        for arm in ARMS:
            per_seed[seed_key][arm], paired[seed_key][arm] = _check_cell(cells[seed][arm], ids, labels, seed, arm)
    mean_accuracy = {
        arm: sum(arms[arm]['correct'] for arms in per_seed.values()) / (n * PROBE_N_SEEDS)
        for arm in ARMS
    }
    primary = _contrast(per_seed, paired, 'signed', 'abs', n, primary=True)
    auxiliary = {f'{lhs}_minus_mb': _contrast(per_seed, paired, lhs, 'mb', n, primary=False)
                 for lhs in ('signed', 'abs')}
    below_floor = [arm for arm in ('signed', 'mb') if mean_accuracy[arm] < ACCURACY_FLOOR]
    return {
        'n': n,
        'seeds': seeds,
        'label_counts': {'0': labels.count(0), '1': labels.count(1)},
        **_input_diagnostics(split),
        'correct_by_seed': {seed: {arm: row['correct'] for arm, row in arms.items()}
                            for seed, arms in per_seed.items()},
        'per_seed': per_seed,
        'mean_accuracy': mean_accuracy,
        'interval_method': 'two-sided paired t across seeds, conditional on the fixed panel',
        't_df': PROBE_N_SEEDS - 1,
        'delta_pp': DELTA_PP,
        'primary': primary,
        'auxiliary': auxiliary,
        'adequacy': {'threshold': ACCURACY_FLOOR, 'adequate': not below_floor, 'below_threshold_arms': below_floor},
        'qualified_primary_decision': (primary['interval_decision'] if not below_floor
                                       else 'not_interpretable_below_accuracy_floor'),
    }
