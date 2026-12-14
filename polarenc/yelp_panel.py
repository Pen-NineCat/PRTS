"""Read the frozen Yelp Review Polarity test panel using the SST-2 vocabulary."""

from __future__ import annotations

import csv
import hashlib
import io
import re
import tarfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import BinaryIO, TextIO

import torch

from .data import MAX_LEN, DataSplit, encode_tokens, normalize
from .frozen_probe_eval import _input_diagnostics, _never_stop

YELP_SOURCE = 'https://s3.amazonaws.com/fast-ai-nlp/yelp_review_polarity_csv.tgz'
YELP_SHA256 = '528f22e286cad085948acbc3bea7e58188416546b0e364d0ae4ca0ce666abe35'
YELP_MEMBER = 'yelp_review_polarity_csv/test.csv'
YELP_PER_LABEL = 19_000

_BLOCK_SIZE = 1024 * 1024
_LABELS = {'1': 0, '2': 1}
# csv.reader(strict=True) checks CSV syntax but still accepts unquoted fields.
_QUOTED_RECORD = re.compile(r'"[^"\r\n]*","(?:[^"]|"")*"(?:\r\n|\r|\n)?')


class _StreamPayload(io.RawIOBase):
    """Expose a tar stream member as non-seekable to TextIOWrapper."""

    def __init__(self, payload: BinaryIO):
        self._payload = payload

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        return self._payload.readinto(buffer)


def _regular(member: tarfile.TarInfo) -> bool:
    return member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and member.sparse is None


def _prove_member(handle: BinaryIO, should_stop: Callable[[], bool]) -> bool:
    """Scan tar headers, without opening payloads, to prove a unique regular target."""
    found = False
    with tarfile.open(fileobj=handle, mode='r|gz') as package:
        for member in package:
            if should_stop():
                return False
            if member.name != YELP_MEMBER:
                continue
            if found:
                raise ValueError(f'Duplicate Yelp test member: {YELP_MEMBER!r}')
            if not _regular(member):
                raise ValueError(f'Yelp test member is not a regular file: {YELP_MEMBER!r}')
            found = True
    if should_stop():
        return False
    if not found:
        raise ValueError(f'Missing Yelp test member: {YELP_MEMBER!r}')
    return True


def _read_csv(
    text: TextIO, vocab: Mapping[str, int], archive_sha256: str, should_stop: Callable[[], bool],
) -> tuple[DataSplit, dict] | None:
    record_lines: list[str] = []

    def lines():
        for line in text:
            record_lines.append(line)
            yield line

    reader = csv.reader(lines(), strict=True)
    counts = [0, 0]
    token_rows, masks, labels = [], [], []
    raw_tokens = truncated_tokens = truncated_rows = empty_rows = 0
    expected_rows = len(counts) * YELP_PER_LABEL
    try:
        while not should_stop():
            record_no = len(labels)
            row = next(reader, None)
            if row is None:
                break
            if len(row) != 2 or not _QUOTED_RECORD.fullmatch(''.join(record_lines)):
                raise ValueError(f'Yelp CSV record {record_no}: expected two quoted columns')
            record_lines.clear()
            if row[0] not in _LABELS:
                raise ValueError(f'Yelp CSV record {record_no}: expected label 1 or 2')
            if record_no >= expected_rows:
                raise ValueError(f'Expected {expected_rows:,} Yelp test rows; found extra records')

            label = _LABELS[row[0]]
            tokens = normalize(row[1].replace(r'\n', ' '))
            raw_length = len(tokens)
            raw_tokens += raw_length
            truncated_tokens += max(0, raw_length - MAX_LEN)
            truncated_rows += raw_length > MAX_LEN
            empty_rows += raw_length == 0
            encoded, mask = encode_tokens(tokens, vocab, max_len=MAX_LEN)
            token_rows.append(encoded)
            masks.append(mask)
            labels.append(label)
            counts[label] += 1
        else:
            return None
    except UnicodeDecodeError as exc:
        raise ValueError(f'Invalid UTF-8 in Yelp test member: {YELP_MEMBER!r}') from exc
    except csv.Error as exc:
        raise ValueError(f'Yelp CSV record {len(labels)}: malformed CSV') from exc

    if should_stop():
        return None
    n = len(labels)
    if n != expected_rows:
        raise ValueError(f'Expected {expected_rows:,} Yelp test rows; got {n:,}')
    if counts != [YELP_PER_LABEL, YELP_PER_LABEL]:
        raise ValueError(f'Expected {YELP_PER_LABEL:,} Yelp test rows per label; '
                         f'got neg={counts[0]}, pos={counts[1]}')
    split = DataSplit(
        ids=torch.arange(n, dtype=torch.long, device='cpu'),
        tokens=torch.tensor(token_rows, dtype=torch.long, device='cpu'),
        mask=torch.tensor(masks, dtype=torch.bool, device='cpu'),
        labels=torch.tensor(labels, dtype=torch.long, device='cpu'),
    )
    effective = _input_diagnostics(split)
    metadata = {
        'dataset': 'Yelp Review Polarity',
        'source': YELP_SOURCE,
        'archive_sha256': archive_sha256,
        'member': YELP_MEMBER,
        'id_mapping': 'zero-based CSV record order; 1=negative (0), 2=positive (1)',
        'encoding': r'UTF-8; replace literal \n with spaces; normalize; truncate right; pad right; empty to a valid UNK',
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


def load_yelp(
    archive: Path, vocab: Mapping[str, int], *, should_stop: Callable[[], bool] = _never_stop,
) -> tuple[DataSplit, dict] | None:
    """Verify the compressed bytes and unique test member before decoding any CSV.

    All passes use the same open handle. Only the exact test member is opened as
    a payload, nothing is extracted to disk, and cancellation returns no split.
    """
    if should_stop():
        return None
    sha256 = hashlib.sha256()
    with Path(archive).open('rb') as handle:
        while not should_stop():
            block = handle.read(_BLOCK_SIZE)
            if not block:
                break
            sha256.update(block)
        else:
            return None
        if should_stop():
            return None
        archive_sha256 = sha256.hexdigest()
        if archive_sha256 != YELP_SHA256:
            raise ValueError('Yelp archive SHA-256 mismatch: expected the pinned release bytes')

        handle.seek(0)
        if not _prove_member(handle, should_stop):
            return None
        handle.seek(0)
        with tarfile.open(fileobj=handle, mode='r|gz') as package:
            for member in package:
                if should_stop():
                    return None
                if member.name != YELP_MEMBER:
                    continue
                if not _regular(member):
                    raise ValueError(f'Yelp test member is not a regular file: {YELP_MEMBER!r}')
                with package.extractfile(member) as payload, io.TextIOWrapper(
                    io.BufferedReader(_StreamPayload(payload)), encoding='utf-8', newline='',
                ) as text:
                    return _read_csv(text, vocab, archive_sha256, should_stop)
    if should_stop():
        return None
    raise ValueError(f'Missing Yelp test member: {YELP_MEMBER!r}')
