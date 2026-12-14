"""External-only use of ACL IMDb v1.0's original labeled training split.

Callers must freeze and verify SST-2-only fitting and selection before loading
this panel. The archive directory name does not designate training data here.
"""

from __future__ import annotations

import hashlib
import re
import tarfile
from collections.abc import Callable, Mapping
from pathlib import Path

import torch

from .data import MAX_LEN, DataSplit, encode_tokens, normalize
from .frozen_probe_eval import IMDB_ARCHIVE_NAME, IMDB_PER_LABEL, _BR, _input_diagnostics, _never_stop

_PANEL = 'aclImdb/train/{neg,pos}'
_LABELS = {'neg': 0, 'pos': 1}
_MEMBER = re.compile(r'aclImdb/train/(neg|pos)/(0|[1-9][0-9]{0,4})_(?:[1-9]|10)\.txt')
_BLOCK_SIZE = 1024 * 1024


def load_long_panel(
    archive: Path, vocab: Mapping[str, int], *, expected_sha256: str,
    should_stop: Callable[[], bool] = _never_stop,
) -> tuple[DataSplit, dict] | None:
    """Verify and encode all 25,000 labeled reviews from the new external panel.

    The caller supplies the frozen archive SHA-256 and SST-2 vocabulary. Labels
    come only from the directory, not the filename rating. CPU rows are sorted
    by ID (neg=0, pos=1; index 0 through 12,499 in each class). Only exact panel
    member payloads are opened and decoded as UTF-8. Stop returns no partial
    data. Diagnostics describe the input using PE4's existing definitions.
    """
    if should_stop():
        return None
    sha256 = hashlib.sha256()
    rows: dict[int, tuple[list[int], list[bool]]] = {}
    counts = [0, 0]
    raw_tokens = truncated_tokens = truncated_rows = empty_rows = 0
    with Path(archive).open('rb') as handle:
        while True:
            if should_stop():
                return None
            block = handle.read(_BLOCK_SIZE)
            if not block:
                break
            sha256.update(block)
        if should_stop():
            return None
        archive_sha256 = sha256.hexdigest()
        if archive_sha256 != expected_sha256:
            raise ValueError('ACL IMDb archive SHA-256 mismatch: expected the pinned release bytes')

        handle.seek(0)
        with tarfile.open(fileobj=handle, mode='r|gz') as package:
            for member in package:
                if should_stop():
                    return None
                match = _MEMBER.fullmatch(member.name)
                if match is None:
                    continue
                if not member.isfile():
                    raise ValueError(f'ACL IMDb panel member is not a regular file: {member.name!r}')
                label, index = _LABELS[match[1]], int(match[2])
                if index >= IMDB_PER_LABEL:
                    raise ValueError(f'ACL IMDb panel index out of range: {member.name!r}')
                item_id = label * IMDB_PER_LABEL + index
                if item_id in rows:
                    raise ValueError(f'Duplicate ACL IMDb panel ID {item_id}: {member.name!r}')
                payload = bytearray()
                with package.extractfile(member) as review:
                    while True:
                        if should_stop():
                            return None
                        block = review.read(_BLOCK_SIZE)
                        if not block:
                            break
                        payload.extend(block)
                try:
                    text = payload.decode('utf-8')
                except UnicodeDecodeError as exc:
                    raise ValueError(f'Invalid UTF-8 in ACL IMDb panel member: {member.name!r}') from exc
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
        raise ValueError(f'Expected {IMDB_PER_LABEL:,} ACL IMDb panel files per label; '
                         f'got neg={counts[0]}, pos={counts[1]}')
    # Bounded and unique indices plus the exact class counts imply contiguity.
    n = len(rows)
    token_rows, masks = zip(*(rows[i] for i in range(n)), strict=True)
    ids = torch.arange(n, dtype=torch.long, device='cpu')
    split = DataSplit(ids=ids, tokens=torch.tensor(token_rows, dtype=torch.long, device='cpu'),
                      mask=torch.tensor(masks, dtype=torch.bool, device='cpu'),
                      labels=ids // IMDB_PER_LABEL)
    effective = _input_diagnostics(split)
    metadata = {
        'dataset': 'Stanford Large Movie Review Dataset v1.0',
        'archive': IMDB_ARCHIVE_NAME,
        'archive_sha256': archive_sha256,
        'panel': _PANEL,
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
