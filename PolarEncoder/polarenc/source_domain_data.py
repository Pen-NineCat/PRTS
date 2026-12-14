"""PE8 pilot sources: official training inputs only, with a shared training vocabulary."""

from __future__ import annotations

import csv
import hashlib
import heapq
import io
import tarfile
import unicodedata
from collections import deque
from collections.abc import Callable, Iterable
from copy import deepcopy
from pathlib import Path
from typing import BinaryIO, TextIO

import torch

from . import data
from .data import MAX_LEN, MAX_VOCAB_SIZE, DataBundle, DataSplit, _Row
from .new_domain_panel import AMAZON
from .yelp_panel import _StreamPayload, _regular

VERSION = 'PE8-pilot-v1'
AMAZON_TRAIN_MEMBER = 'amazon_review_polarity_csv/train.csv'
_AMAZON_ARCHIVE = 'amazon_review_polarity_csv.tgz'
_AMAZON_TRAIN_PER_LABEL = 1_800_000
_PER_LABEL = {'train': 1024, 'valid': 256, 'calibration': 256}
_DOMAINS = ('sst2', 'amazon')
_RANKED = tuple[int, int, tuple[str, ...]]  # (big-endian rank, numeric ID, full tokens)
_FIELDS = ('ids', 'labels', 'tokens', 'mask')  # also the encoded digest field order


def _never_stop() -> bool:
    return False


def _rank(domain: str, row_id: int) -> int:
    return int.from_bytes(hashlib.sha256(f'{VERSION}:{domain}:{row_id}'.encode('utf-8')).digest(), 'big')


def _take_block(
    domain: str, name: str, queues: tuple[deque[_RANKED], deque[_RANKED]],
    seen: set[tuple[str, ...]], stopped: Callable[[], bool],
) -> list[_Row] | None:
    quota = _PER_LABEL[name]
    counts = [0, 0]
    selected = []
    while counts != [quota, quota]:
        if stopped():
            return None
        active = [label for label in (0, 1) if counts[label] < quota]
        for label in active:
            if not queues[label]:
                raise ValueError(f'{domain} {name}: insufficient distinct nonempty label {label} '
                                 f'samples ({counts[label]} of {quota})')
        # A full label waits for the next block; only active labels can claim text.
        label = min(active, key=lambda y: queues[y][0][:2])
        _, row_id, tokens = queues[label].popleft()
        if not tokens or tokens in seen:
            continue
        seen.add(tokens)
        counts[label] += 1
        selected.append(_Row(row_id, tokens, label))
    return sorted(selected, key=lambda row: row.id)


def _ids_digest(ids: list[int]) -> str:
    return data._sha(data._json_bytes(ids))


def _sst2_source(path: str | Path, stopped: Callable[[], bool]) -> tuple[dict, dict] | None:
    rows, digest = data._read_source(path, fixture=False)
    if stopped():
        return None
    # Same group and prefix operations as data.prepare(stage='formal'), but no
    # unnecessary token encoding or construction of the old vocabulary.
    groups = data._groups(rows)
    valid, formal_train = data._select_prefix(groups, 'valid', target=(1, 10), proper=True)
    pilot, _ = data._sample(formal_train, 'pilot', data.PILOT_SIZE)
    calibration, _ = data._sample(pilot, 'calibration', data.CALIBRATION_SIZE)
    formal_pools = {name: data._ordered_rows(pool) for name, pool in zip(
        _PER_LABEL, (formal_train, valid, calibration), strict=True,
    )}
    calibration_ids = {row.id for row in formal_pools['calibration']}
    pools = {**formal_pools, 'train': [row for row in formal_pools['train'] if row.id not in calibration_ids]}
    selected = {}
    seen: set[tuple[str, ...]] = set()
    for name in _PER_LABEL:
        if stopped():
            return None
        ranked = ([], [])
        for row in pools[name]:
            ranked[row.label].append((_rank('sst2', row.id), row.id, row.tokens))
        queues = (deque(sorted(ranked[0])), deque(sorted(ranked[1])))
        block = _take_block('sst2', name, queues, seen, stopped)
        if block is None:
            return None
        selected[name] = block
    return selected, {
        'kind': 'GLUE SST-2 original train.tsv',
        'file': 'train.tsv',
        'raw_sha256': digest,
        'id': '1-based physical TSV line number; header is line 1',
        'official_label_counts': dict(zip(('0', '1'), data.OFFICIAL_TRAIN_LABEL_COUNTS, strict=True)),
        'formal_data_version': data.DATA_VERSION,
        'formal_hash_prefixes': dict(data._HASH_PREFIXES),
        'formal_pool_ids_sha256': {
            name: _ids_digest([row.id for row in pool]) for name, pool in formal_pools.items()
        },
        'eligible_pool_ids_sha256': {
            name: _ids_digest([row.id for row in pool]) for name, pool in pools.items()
        },
        'train_exclusion': 'entire formal calibration pool, not just its PE8 selections',
    }


class _LowestDistinct:
    """Streaming lowest-ranked representative per distinct nonempty Amazon text."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.heap: list[_RANKED] = []
        self.active: dict[tuple[str, ...], _RANKED] = {}

    def offer(self, rank: int, row_id: int, body: str) -> None:
        # Use a min-heap of negated keys to evict the largest retained rank.
        key = (-rank, -row_id)
        full = len(self.active) == self.capacity
        if full and key <= self.heap[0][:2]:
            return  # Cannot improve a representative or enter the retained prefix.
        tokens = data.normalize(body.replace(r'\n', ' '))
        if not tokens:
            return
        current = self.active.get(tokens)
        if current is not None:
            if key <= current[:2]:
                return
        elif full:
            _, _, worst = heapq.heappop(self.heap)
            del self.active[worst]
        entry = (*key, tokens)
        self.active[tokens] = entry
        heapq.heappush(self.heap, entry)
        while self.active.get(self.heap[0][2]) is not self.heap[0]:
            heapq.heappop(self.heap)
        if len(self.heap) > 2 * self.capacity:
            self.heap = list(self.active.values())
            heapq.heapify(self.heap)

    def queue(self) -> deque[_RANKED]:
        return deque(sorted((-rank, -row_id, tokens) for rank, row_id, tokens in self.active.values()))


def _amazon_records(text: TextIO, stopped: Callable[[], bool]) -> dict | None:
    # Each class needs K rows across all blocks. The other class can claim at
    # most K texts in total, so keeping the best 2K distinct texts per label
    # suffices, even when every selected opposite-label row conflicts.
    keep = 2 * sum(_PER_LABEL.values())
    pools = (_LowestDistinct(keep), _LowestDistinct(keep))
    counts = [0, 0]
    records = csv.reader(text, strict=True)
    row_id = 0
    try:
        while not stopped():
            record = next(records, None)
            if record is None:
                break
            if len(record) != 3 or record[0] not in AMAZON['label_mapping']:
                raise ValueError(f'Malformed Amazon train CSV record {row_id}: expected label, title, body')
            label = AMAZON['label_mapping'][record[0]]
            counts[label] += 1
            if counts[label] > _AMAZON_TRAIN_PER_LABEL:
                raise ValueError(f'Amazon train CSV record {row_id}: too many label {label} records')
            pools[label].offer(_rank('amazon', row_id), row_id, record[2])
            row_id += 1
        else:
            return None
    except (csv.Error, UnicodeDecodeError) as exc:
        raise ValueError(f'Invalid Amazon train CSV near record {row_id}') from exc
    if stopped():
        return None
    if counts != [_AMAZON_TRAIN_PER_LABEL] * 2:
        raise ValueError(f'Amazon train label counts differ from the release: {counts}')
    queues = (pools[0].queue(), pools[1].queue())
    selected = {}
    seen: set[tuple[str, ...]] = set()
    for name in _PER_LABEL:
        block = _take_block('amazon', name, queues, seen, stopped)
        if block is None:
            return None
        selected[name] = block
    return selected


def _verify_archive(handle: BinaryIO, archive: Path, stopped: Callable[[], bool]) -> str | None:
    digest = hashlib.sha256()
    size = 0
    while not stopped():
        block = handle.read(1024 * 1024)
        if not block:
            break
        digest.update(block)
        size += len(block)
    else:
        return None
    if stopped():
        return None
    sha = digest.hexdigest()
    if size != AMAZON['bytes'] or sha != AMAZON['sha256']:
        raise ValueError(f'{archive}: Amazon published byte count or SHA-256 mismatch')
    handle.seek(0)
    return sha


def _amazon_source(path: str | Path, stopped: Callable[[], bool]) -> tuple[dict, dict] | None:
    archive = Path(path)
    if archive.name != _AMAZON_ARCHIVE or (archive := archive.resolve(strict=True)).name != _AMAZON_ARCHIVE:
        raise ValueError(f'Expected the original {_AMAZON_ARCHIVE} archive')
    selected = None
    with archive.open('rb') as handle:
        sha = _verify_archive(handle, archive, stopped)
        if sha is None:
            return None
        with tarfile.open(fileobj=handle, mode='r|gz') as tar:
            for member in tar:
                if stopped():
                    return None
                if member.name != AMAZON_TRAIN_MEMBER:
                    continue  # Advance by tar metadata only; never open other payloads.
                if selected is not None or not _regular(member):
                    raise ValueError(f'{archive}: expected a unique regular member {AMAZON_TRAIN_MEMBER}')
                with tar.extractfile(member) as payload, io.TextIOWrapper(
                    io.BufferedReader(_StreamPayload(payload)), encoding='utf-8', newline='',
                ) as text:
                    selected = _amazon_records(text, stopped)
                if selected is None:
                    return None
    if stopped():
        return None
    if selected is None:
        raise ValueError(f'{archive}: missing train member {AMAZON_TRAIN_MEMBER}')
    return selected, {
        'kind': AMAZON['name'],
        'url': AMAZON['url'],
        'file': _AMAZON_ARCHIVE,
        'raw_sha256': sha,
        'archive_bytes': AMAZON['bytes'],
        'member': AMAZON_TRAIN_MEMBER,
        'id': '0-based CSV record number; no header',
        'official_label_counts': dict.fromkeys(('0', '1'), _AMAZON_TRAIN_PER_LABEL),
        'label_mapping': dict(AMAZON['label_mapping']),
        'input': r'body only (title ignored); literal \n becomes a space before normalization',
    }


def _encoded_digest(split: DataSplit) -> str:
    digest = hashlib.sha256()
    for name in _FIELDS:
        values = getattr(split, name).detach().numpy()
        digest.update(values.astype('u1' if name == 'mask' else '<i8', copy=False).tobytes())
    return digest.hexdigest()


def _vocab_digest(vocab: dict[str, int]) -> str:
    return data._sha(data._json_bytes(sorted(vocab, key=vocab.__getitem__)))


def _bundle(domain: str, blocks: dict, source: dict, vocab: dict[str, int],
            stopped: Callable[[], bool]) -> DataBundle | None:
    splits, stats = {}, {}
    for name, rows in blocks.items():
        if stopped():
            return None
        split, summary = data._encode_split(data._groups(rows), rows, vocab, MAX_LEN)
        splits[name] = split
        stats[name] = {
            **summary,
            'ids': [row.id for row in rows],
            'normalized_sha256': data._sha(data._json_bytes([[r.id, r.label, r.tokens] for r in rows])),
            'encoded_sha256': _encoded_digest(split),
        }
    metadata = {
        'stage': 'pilot',
        'domain': domain,
        'source': source,
        'protocol': {
            'version': VERSION,
            'rank': f'SHA-256(UTF-8 "{VERSION}:{{domain}}:{{id}}"), then numeric ID',
            'splits': list(_PER_LABEL),
            'per_label': dict(_PER_LABEL),
            'selection': 'take in rank order within label; lowest rank among labels still needing rows; '
                         'skip empty or already selected full normalized text; output ascending IDs',
            'normalization': 'data.normalize (NFKC, casefold, Unicode alphanumeric runs or individual P/S)',
            'unicode_database': unicodedata.unidata_version,
            'max_len': MAX_LEN,
            'max_vocab_size': MAX_VOCAB_SIZE,
            'vocab': 'untruncated selected SST-2 + Amazon train rows only; data.build_vocab',
            'ids_sha256': 'SHA-256 of compact JSON ID array',
            'normalized_sha256': 'SHA-256 of compact UTF-8 JSON [id, label, full tokens] rows in ID order',
            'encoded_sha256': 'SHA-256 of contiguous C-order ids, labels, tokens (LE int64) then mask (uint8)',
        },
        'splits': stats,
        'vocab_sha256': _vocab_digest(vocab),
        'vocab_size': len(vocab),
    }
    return DataBundle(**splits, vocab_size=len(vocab), fingerprint=data._sha(data._json_bytes(metadata)),
                      metadata=metadata, vocab=vocab)


def prepare_sources(
    sst2_path: str | Path, amazon_path: str | Path, *, stopped: Callable[[], bool] = _never_stop,
) -> dict[str, DataBundle] | None:
    """Verify and sample both official training sources; return None if stopped.

    ``valid`` is internal selection and ``calibration`` is initial/admission
    calibration. Neither split is used to learn the vocabulary or train weights.
    """
    if stopped():
        return None
    sst2 = _sst2_source(sst2_path, stopped)
    if sst2 is None or stopped():
        return None
    amazon = _amazon_source(amazon_path, stopped)
    if amazon is None or stopped():
        return None
    sources = dict(zip(_DOMAINS, (sst2, amazon), strict=True))
    vocab = data.build_vocab(row.tokens for blocks, _ in sources.values() for row in blocks['train'])
    result = {}
    for domain, (blocks, source) in sources.items():
        bundle = _bundle(domain, blocks, source, vocab, stopped)
        if bundle is None:
            return None
        result[domain] = bundle
    return None if stopped() else result


def freeze_sources(sources: dict[str, DataBundle]) -> dict:
    """Create an independent, I/O-free snapshot for ``torch.save``.

    The payload contains only standard containers/scalars and CPU tensors, and
    can be loaded with ``torch.load(..., weights_only=True, map_location='cpu')``.
    """
    if set(sources) != set(_DOMAINS) or sources['sst2'].vocab != sources['amazon'].vocab:
        raise ValueError('Expected SST-2 and Amazon bundles sharing one vocabulary')
    return {
        'version': VERSION,
        'vocab': dict(sources['sst2'].vocab),
        'domains': {
            domain: {
                'metadata': deepcopy(sources[domain].metadata),
                'fingerprint': sources[domain].fingerprint,
                'splits': {
                    name: {field: getattr(getattr(sources[domain], name), field).detach().cpu().clone()
                           for field in _FIELDS}
                    for name in _PER_LABEL
                },
            }
            for domain in _DOMAINS
        },
    }


def thaw_sources(payload: dict) -> dict[str, DataBundle]:
    """Verify and restore encoded bundles without reading either raw source.

    Content digests detect inconsistency, not origin of an untrusted cache; bind
    the fingerprints to the run manifest or separately verify the frozen file.
    Restored tensors share storage with those in the payload.
    """
    try:
        if payload['version'] != VERSION or set(payload['domains']) != set(_DOMAINS):
            raise ValueError('Wrong PE8 source cache version or domains')
        vocab = dict(payload['vocab'])
        if not 2 <= len(vocab) <= MAX_VOCAB_SIZE or vocab.get(data.PAD) != 0 or vocab.get(data.UNK) != 1:
            raise ValueError('Invalid PE8 source cache vocabulary')
        if any(type(k) is not str or type(v) is not int for k, v in vocab.items()) or (
            sorted(vocab.values()) != list(range(len(vocab)))
        ):
            raise ValueError('Invalid PE8 source cache vocabulary')
        vocab_digest = _vocab_digest(vocab)
        expected_sha = {'sst2': data.OFFICIAL_TRAIN_SHA256, 'amazon': AMAZON['sha256']}
        result = {}
        for domain in _DOMAINS:
            entry = payload['domains'][domain]
            meta, fingerprint = deepcopy(entry['metadata']), entry['fingerprint']
            if (meta['domain'] != domain or meta['stage'] != 'pilot' or meta['protocol']['version'] != VERSION
                or meta['protocol']['per_label'] != _PER_LABEL or meta['protocol']['max_len'] != MAX_LEN
                or meta['source']['raw_sha256'] != expected_sha[domain]
                or meta['vocab_size'] != len(vocab) or meta['vocab_sha256'] != vocab_digest
                or data._sha(data._json_bytes(meta)) != fingerprint
                or set(entry['splits']) != set(_PER_LABEL) or set(meta['splits']) != set(_PER_LABEL)):
                raise ValueError(f'Invalid PE8 {domain} source cache provenance or fingerprint')
            splits, seen_ids = {}, set()
            for name, per_label in _PER_LABEL.items():
                split = DataSplit(**entry['splits'][name])
                stats = meta['splits'][name]
                for field in _FIELDS:
                    value = getattr(split, field)
                    shape = (2 * per_label, MAX_LEN) if field in ('tokens', 'mask') else (2 * per_label,)
                    dtype = torch.bool if field == 'mask' else torch.long
                    if not isinstance(value, torch.Tensor) or value.shape != shape or value.dtype != dtype or (
                        value.device.type != 'cpu' or value.layout != torch.strided
                    ):
                        raise ValueError(f'Invalid PE8 {domain} {name} {field} tensor')
                ids = split.ids.tolist()
                if (ids != stats['ids'] or ids != sorted(set(ids)) or not seen_ids.isdisjoint(ids)
                    or ids[0] < (2 if domain == 'sst2' else 0) or stats['ids_sha256'] != _ids_digest(ids)
                    or split.labels.tolist().count(0) != per_label or split.labels.tolist().count(1) != per_label
                    or stats['label_counts'] != {'0': per_label, '1': per_label}
                    or stats['encoded_sha256'] != _encoded_digest(split)):
                    raise ValueError(f'Invalid PE8 {domain} {name} content or encoded digest')
                seen_ids.update(ids)
                splits[name] = split
            result[domain] = DataBundle(**splits, vocab_size=len(vocab), fingerprint=fingerprint,
                                        metadata=meta, vocab=vocab)
        return result
    except (KeyError, TypeError) as exc:
        raise ValueError('Malformed PE8 source cache') from exc
