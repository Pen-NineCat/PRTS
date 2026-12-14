"""Pinned Amazon product reviews and TweetEval binary sentiment panels for PE7."""
from __future__ import annotations

import csv
import hashlib
import heapq
import io
import tarfile
from pathlib import Path
from statistics import median

import torch

from .data import MAX_LEN, DataSplit, encode_tokens, normalize
from .frozen_probe_eval import _input_diagnostics, _never_stop
from .yelp_panel import _StreamPayload, _regular

AMAZON = dict(
    name='Amazon Review Polarity', url='https://s3.amazonaws.com/fast-ai-nlp/amazon_review_polarity_csv.tgz',
    sha256='d2a3ee7a214497a5d1b8eaed7c8d7ba2737de00ada3b0ec46243983efa100361', bytes=688339454,
    member='amazon_review_polarity_csv/test.csv', test_per_class=200000, panel_per_class=4000,
    sample_prefix='PE7-amazon-v1:', label_mapping={'1': 0, '2': 1}, input_column='body (title ignored)',
)
TWEET = dict(
    name='TweetEval sentiment', url='https://raw.githubusercontent.com/cardiffnlp/tweeteval/',
    commit='4fbd22cd78421f05b1ecdb4fc5725bc7a7bd8f66', dir='datasets/sentiment',
    files={'test_text.txt': {'git_blob_sha1': '95fe0b5fdfaba658fca9e4d85ab9e5224bc67bbe', 'bytes': 1156877},
           'test_labels.txt': {'git_blob_sha1': 'e3cf7395a85ad38caf6b53cfdeeefd7fbf2dcc48', 'bytes': 24568}},
    n=12284, official_label_counts={'0': 3972, '1': 5937, '2': 2375},
    label_mapping={'0': 0, '1': None, '2': 1},
)


def _amazon_records(text, *, per_class, keep, prefix, stopped):
    if not 0 < keep <= per_class:
        raise ValueError('Invalid Amazon sample size')
    heaps = [[], []]
    counts = [0, 0]
    expected = 2 * per_class
    for i, record in enumerate(csv.reader(text, strict=True)):
        if stopped():
            return None
        if i >= expected or len(record) != 3 or record[0] not in AMAZON['label_mapping']:
            raise ValueError(f'Malformed Amazon test record {i}')
        label = AMAZON['label_mapping'][record[0]]
        counts[label] += 1
        rank = int.from_bytes(hashlib.sha256(f'{prefix}{i}'.encode()).digest(), 'big')
        item = (-rank, -i, record[2])
        heap = heaps[label]
        if len(heap) < keep:
            heapq.heappush(heap, item)
        elif item[:2] > heap[0][:2]:
            heapq.heapreplace(heap, item)
    if stopped():
        return None
    if counts != [per_class, per_class]:
        raise ValueError(f'Amazon test label counts differ from the release: {counts}')
    return sorted((-ii, label, body.replace(r'\n', ' ')) for label, heap in enumerate(heaps) for _, ii, body in heap)


def _encoded(rows, vocab, provenance, stopped):
    ids, labels, tokens, masks, lengths = [], [], [], [], []
    for i, label, text in rows:
        if stopped():
            return None
        all_tokens = normalize(text)
        encoded, mask = encode_tokens(all_tokens, vocab, max_len=MAX_LEN)
        ids.append(i)
        labels.append(label)
        lengths.append(len(all_tokens))
        tokens.append(encoded)
        masks.append(mask)
    if not ids or ids != sorted(set(ids)) or set(labels) != {0, 1}:
        raise ValueError('Bad panel IDs or labels')
    split = DataSplit(torch.tensor(ids, dtype=torch.long), torch.tensor(tokens, dtype=torch.long),
                      torch.tensor(masks, dtype=torch.bool), torch.tensor(labels, dtype=torch.long))
    effective = _input_diagnostics(split)
    n_empty = lengths.count(0)
    x_digest = hashlib.sha256(split.tokens.numpy().astype('<i8', copy=False).tobytes() + split.mask.numpy().tobytes())
    stats = dict(source=provenance, n=len(ids), label_counts={str(y): labels.count(y) for y in (0, 1)},
                 max_len=MAX_LEN, median_raw_tokens=median(lengths), raw_tokens=sum(lengths),
                 truncated_rows=sum(n > MAX_LEN for n in lengths),
                 truncated_tokens=sum(max(n - MAX_LEN, 0) for n in lengths), empty_rows=n_empty,
                 oov_tokens=effective['unknown_tokens'] - n_empty,
                 input_digest=x_digest.hexdigest(), **effective)
    return split, stats


def _find_only_test(handle, archive, target, stopped):
    found = False
    with tarfile.open(fileobj=handle, mode='r|gz') as tar:
        for member in tar:
            if stopped():
                return False
            if member.name != target:
                continue
            if found or not _regular(member):
                raise ValueError(f'{archive}: expected a unique regular member {target}')
            found = True
    if stopped():
        return False
    if not found:
        raise ValueError(f'{archive}: missing test member {target}')
    return True


def load_amazon(archive, vocab, *, stopped=_never_stop):
    archive = Path(archive)
    with archive.open('rb') as handle:
        h = hashlib.sha256()
        size = 0
        while not stopped():
            block = handle.read(1024 * 1024)
            if not block:
                break
            h.update(block)
            size += len(block)
        if stopped():
            return None
        if size != AMAZON['bytes'] or h.hexdigest() != AMAZON['sha256']:
            raise ValueError(f'{archive}: Amazon published byte count or SHA-256 mismatch')
        handle.seek(0)
        target = AMAZON['member']
        if not _find_only_test(handle, archive, target, stopped):
            return None
        handle.seek(0)
        with tarfile.open(fileobj=handle, mode='r|gz') as tar:
            for member in tar:
                if stopped():
                    return None
                if member.name != target:
                    continue
                if not _regular(member):
                    raise ValueError(f'{archive}: Amazon test member is not a regular file')
                with tar.extractfile(member) as payload, io.TextIOWrapper(
                    io.BufferedReader(_StreamPayload(payload)), encoding='utf-8', newline='',
                ) as text:
                    sampled = _amazon_records(text, per_class=AMAZON['test_per_class'],
                                              keep=AMAZON['panel_per_class'], prefix=AMAZON['sample_prefix'],
                                              stopped=stopped)
                return None if sampled is None else _encoded(sampled, vocab, AMAZON, stopped)
    raise ValueError(f'{archive}: Amazon test member disappeared')


def _git_blob(payload):
    return hashlib.sha1(f'blob {len(payload)}\0'.encode('ascii') + payload).hexdigest()


def _lines(raw):
    parts = raw.split(b'\n')
    if parts[-1] != b'':
        raise ValueError('TweetEval release files must have a final LF')
    return [line.removesuffix(b'\r').decode('utf-8') for line in parts[:-1]]


def _social_rows(text, labels, expected):
    if len(text) != len(labels) or len(text) != expected:
        raise ValueError('TweetEval official text/label lengths do not match')
    counts = dict.fromkeys(TWEET['label_mapping'], 0)
    rows = []
    for i, (sentence, label) in enumerate(zip(text, labels, strict=True)):
        if label not in counts:
            raise ValueError(f'Unexpected TweetEval label at row {i}')
        counts[label] += 1
        mapped = TWEET['label_mapping'][label]
        if mapped is not None:
            rows.append((i, mapped, sentence))
    return rows, counts


def load_tweet(directory, vocab, *, stopped=_never_stop):
    payloads = []
    content_hashes = {}
    for filename, check in TWEET['files'].items():
        if stopped():
            return None
        raw = (Path(directory) / filename).read_bytes()
        if len(raw) != check['bytes'] or _git_blob(raw) != check['git_blob_sha1']:
            raise ValueError(f'{filename}: TweetEval official test Git blob mismatch')
        content_hashes[filename] = hashlib.sha256(raw).hexdigest()
        payloads.append(raw)
    rows, counts = _social_rows(*(_lines(raw) for raw in payloads), TWEET['n'])
    if counts != TWEET['official_label_counts']:
        raise ValueError('TweetEval sentiment official test class counts do not agree with the release')
    return _encoded(rows, vocab, dict(**TWEET, sha256=content_hashes), stopped)
