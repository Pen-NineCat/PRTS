"""PE8 formal training sources and I/O-free encoded cache; no evaluation inputs."""

from __future__ import annotations

import csv
import hashlib
import io
import tarfile
import unicodedata
from collections import deque
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import TextIO

import torch

from . import data
from .data import MAX_LEN, MAX_VOCAB_SIZE, DataBundle, DataSplit, _Row
from .source_domain_data import (
    AMAZON, AMAZON_TRAIN_MEMBER, _AMAZON_ARCHIVE, _AMAZON_TRAIN_PER_LABEL, _encoded_digest,
    _ids_digest, _LowestDistinct, _never_stop, _vocab_digest,
)
from .yelp_panel import _regular, _StreamPayload

VERSION = 'PE8-formal-v1'
_DOMAINS = ('sst2', 'amazon')
_SPLITS = ('train', 'valid', 'calibration')
_PER_LABEL = dict(zip(_SPLITS, (20_000, 2_000, 384), strict=True))
_FIELDS = ('ids', 'labels', 'tokens', 'mask')
_Ranked = tuple[int, int, tuple[str, ...]]
_Blocks = dict[str, list[_Row]]
_Stop = Callable[[], bool]


class _Shortfall(ValueError):
    pass


def _rank(domain: str, row_id: int) -> int:
    return int.from_bytes(hashlib.sha256(f'{VERSION}:{domain}:{row_id}'.encode('utf-8')).digest(), 'big')


def _take_block(domain: str, name: str, quota: int, queues: tuple[deque[_Ranked], deque[_Ranked]],
                seen: set[tuple[str, ...]], stopped: _Stop) -> list[_Row] | None:
    counts = [0, 0]
    selected = []
    while counts != [quota, quota]:
        if stopped():
            return None
        active = [label for label in (0, 1) if counts[label] < quota]
        for label in active:
            if not queues[label]:
                raise _Shortfall(f'{domain} {name}: insufficient distinct nonempty label {label} '
                                 f'samples ({counts[label]} of {quota})')
        # Only labels still needing rows can claim a text in this block.
        label = min(active, key=lambda y: queues[y][0][:2])
        _, row_id, tokens = queues[label].popleft()
        if not tokens or tokens in seen:
            continue
        seen.add(tokens)
        counts[label] += 1
        selected.append(_Row(row_id, tokens, label))
    return sorted(selected, key=lambda row: row.id)


def _sst2_pools(rows: list[_Row], *, pilot_size: int, calibration_size: int,
                stopped: _Stop) -> tuple[_Blocks, _Blocks] | None:
    if stopped():
        return None
    groups = data._groups(rows)
    valid, formal_train = data._select_prefix(groups, 'valid', target=(1, 10), proper=True)
    if stopped():
        return None
    pilot, _ = data._sample(formal_train, 'pilot', pilot_size)
    calibration, _ = data._sample(pilot, 'calibration', calibration_size)
    formal = dict(zip(_SPLITS, map(data._ordered_rows, (formal_train, valid, calibration)), strict=True))
    calibration_ids = {row.id for row in formal['calibration']}
    eligible = {**formal, 'train': [row for row in formal['train'] if row.id not in calibration_ids]}
    return None if stopped() else (formal, eligible)


def _select_sst2(eligible: _Blocks, quotas: dict[str, int], stopped: _Stop) -> _Blocks | None:
    selected, seen = {}, set()
    for name in _SPLITS:
        ranked: tuple[list[_Ranked], list[_Ranked]] = ([], [])
        for row in eligible[name]:
            if stopped():
                return None
            if row.tokens:
                ranked[row.label].append((_rank('sst2', row.id), row.id, row.tokens))
        queues = (deque(sorted(ranked[0])), deque(sorted(ranked[1])))
        block = _take_block('sst2', name, quotas[name], queues, seen, stopped)
        if block is None:
            return None
        selected[name] = block
    return None if stopped() else selected


def _sst2_capacity(eligible: _Blocks, quotas: dict[str, int], stopped: _Stop) -> dict | None:
    pools = {}
    try:
        selected = _select_sst2(eligible, quotas, stopped)
        if selected is None:
            return None
        shortfall = None
    except _Shortfall as exc:
        shortfall = str(exc)
    for name in _SPLITS:
        by_label: tuple[set[tuple[str, ...]], set[tuple[str, ...]]] = (set(), set())
        for row in eligible[name]:
            if stopped():
                return None
            if row.tokens:
                by_label[row.label].add(row.tokens)
        negative, positive = by_label
        shared = len(negative & positive)
        pools[name] = {'nonempty_unique_by_label': {'0': len(negative), '1': len(positive)},
                       'cross_label_overlap': shared, 'nonempty_unique': len(negative) + len(positive) - shared}
    return None if stopped() else {
        'version': VERSION, 'per_label': dict(quotas), 'pools': pools,
        'feasible': shortfall is None, 'shortfall': shortfall,
    }


def _official_sst2_pools(path: str | Path, stopped: _Stop) -> tuple[tuple[_Blocks, _Blocks], str] | None:
    if stopped():
        return None
    rows, digest = data._read_source(path, fixture=False)
    pools = _sst2_pools(rows, pilot_size=data.PILOT_SIZE, calibration_size=data.CALIBRATION_SIZE,
                       stopped=stopped)
    return None if pools is None else (pools, digest)


def check_sst2_capacity(sst2_path: str | Path, *, stopped: _Stop = _never_stop) -> dict | None:
    """Report SST-2 train-only per-pool unique counts and exact formal quota feasibility.

    This diagnostic reads no Amazon data, creates no tensors/cache and never trains.
    Per-label unique counts alone are not the gate: shared texts can be claimed
    by only one label, so the exact formal greedy ranking must also succeed.
    """
    source = _official_sst2_pools(sst2_path, stopped)
    if source is None:
        return None
    (_, eligible), _ = source
    return _sst2_capacity(eligible, _PER_LABEL, stopped)


def _sst2_identity(sha: str, label_counts: tuple[int, int]) -> dict:
    return {
        'kind': 'GLUE SST-2 original train.tsv', 'file': 'train.tsv', 'raw_sha256': sha,
        'id': '1-based physical TSV line number; header is line 1',
        'official_label_counts': dict(zip(('0', '1'), label_counts, strict=True)),
        'formal_data_version': data.DATA_VERSION,
        'formal_hash_prefixes': dict(data._HASH_PREFIXES),
        'train_exclusion': 'entire formal calibration pool, not just its PE8 selections',
    }


def _sst2_source(path: str | Path, stopped: _Stop) -> tuple[_Blocks, dict] | None:
    source = _official_sst2_pools(path, stopped)
    if source is None:
        return None
    (formal, eligible), digest = source
    selected = _select_sst2(eligible, _PER_LABEL, stopped)
    if selected is None:
        return None
    return selected, {
        **_sst2_identity(digest, data.OFFICIAL_TRAIN_LABEL_COUNTS),
        'formal_pool_ids_sha256': {name: _ids_digest([row.id for row in formal[name]]) for name in _SPLITS},
        'eligible_pool_ids_sha256': {name: _ids_digest([row.id for row in eligible[name]]) for name in _SPLITS},
    }


def _amazon_records(text: TextIO, *, quotas: dict[str, int], release_per_label: int,
                    stopped: _Stop, rank: Callable[[str, int], int] = _rank) -> _Blocks | None:
    # For K per label over all blocks, at most K opposite-label winners can
    # invalidate candidates. Same-label repeats are represented by their best
    # rank. Thus 2K distinct candidates per label suffice without a CSV rescan.
    keep = 2 * sum(quotas.values())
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
            if counts[label] > release_per_label:
                raise ValueError(f'Amazon train CSV record {row_id}: too many label {label} records')
            pools[label].offer(rank('amazon', row_id), row_id, record[2])
            row_id += 1
        else:
            return None
    except (csv.Error, UnicodeDecodeError) as exc:
        raise ValueError(f'Invalid Amazon train CSV near record {row_id}') from exc
    if stopped():
        return None
    if counts != [release_per_label] * 2:
        raise ValueError(f'Amazon train label counts differ from the release: {counts}')
    queues = (pools[0].queue(), pools[1].queue())
    del pools
    selected, seen = {}, set()
    for name in _SPLITS:
        block = _take_block('amazon', name, quotas[name], queues, seen, stopped)
        if block is None:
            return None
        selected[name] = block
    return None if stopped() else selected


def _amazon_identity(sha: str, archive_bytes: int, train_per_label: int) -> dict:
    return {
        'kind': AMAZON['name'], 'url': AMAZON['url'], 'file': _AMAZON_ARCHIVE, 'raw_sha256': sha,
        'archive_bytes': archive_bytes, 'member': AMAZON_TRAIN_MEMBER, 'id': '0-based CSV record number; no header',
        'official_label_counts': dict.fromkeys(('0', '1'), train_per_label),
        'label_mapping': dict(AMAZON['label_mapping']),
        'input': r'body only (title ignored); literal \n becomes a space before normalization',
    }


def _amazon_source(path: str | Path, *, quotas: dict[str, int], identity: dict,
                   stopped: _Stop) -> tuple[_Blocks, dict] | None:
    if stopped():
        return None
    archive = Path(path)
    if archive.name != _AMAZON_ARCHIVE or (archive := archive.resolve(strict=True)).name != _AMAZON_ARCHIVE:
        raise ValueError(f'Expected the original {_AMAZON_ARCHIVE} archive')
    selected = None
    with archive.open('rb') as handle:
        # The byte-level digest authenticates the original whole artifact. No
        # payload other than the unique regular training member is opened/decoded.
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
        if size != identity['archive_bytes'] or digest.hexdigest() != identity['raw_sha256']:
            raise ValueError(f'{archive}: Amazon published byte count or SHA-256 mismatch')
        handle.seek(0)
        with tarfile.open(fileobj=handle, mode='r|gz') as tar:
            for member in tar:
                if stopped():
                    return None
                if member.name != AMAZON_TRAIN_MEMBER:
                    continue
                if selected is not None or not _regular(member):
                    raise ValueError(f'{archive}: expected a unique regular member {AMAZON_TRAIN_MEMBER}')
                with tar.extractfile(member) as payload, io.TextIOWrapper(
                    io.BufferedReader(_StreamPayload(payload)), encoding='utf-8', newline='',
                ) as text:
                    selected = _amazon_records(text, quotas=quotas,
                                               release_per_label=identity['official_label_counts']['0'],
                                               stopped=stopped)
                if selected is None:
                    return None
    if stopped():
        return None
    if selected is None:
        raise ValueError(f'{archive}: missing train member {AMAZON_TRAIN_MEMBER}')
    return selected, deepcopy(identity)


def _official_identities() -> dict[str, dict]:
    return {
        'sst2': _sst2_identity(data.OFFICIAL_TRAIN_SHA256, data.OFFICIAL_TRAIN_LABEL_COUNTS),
        'amazon': _amazon_identity(AMAZON['sha256'], AMAZON['bytes'], _AMAZON_TRAIN_PER_LABEL),
    }


def _protocol(quotas: dict[str, int]) -> dict:
    return {
        'version': VERSION,
        'rank': f'SHA-256(UTF-8 "{VERSION}:{{domain}}:{{id}}"), then numeric ID',
        'splits': list(_SPLITS), 'per_label': dict(quotas),
        'selection': 'take in rank order within label; lowest rank among labels still needing rows; '
                     'skip empty or already selected full normalized text in this domain; output ascending IDs',
        'amazon_retained_distinct_per_label': 2 * sum(quotas.values()),
        'normalization': 'data.normalize (NFKC, casefold, Unicode alphanumeric runs or individual P/S)',
        'unicode_database': unicodedata.unidata_version,
        'max_len': MAX_LEN, 'max_vocab_size': MAX_VOCAB_SIZE,
        'vocab': 'untruncated selected SST-2 + Amazon train rows only; data.build_vocab',
        'length_matching': False, 'cross_domain_deduplication': False,
        'independent_of_pe8_pilot': False, 'pilot_overlap': 'permitted; not measured',
        'ids_sha256': 'SHA-256 of compact JSON ID array',
        'normalized_sha256': 'SHA-256 of compact UTF-8 JSON [id, label, full tokens] rows in ID order',
        'encoded_sha256': 'SHA-256 of contiguous C-order ids, labels, tokens (LE int64) then mask (uint8)',
    }


def _normalized_digest(rows: list[_Row]) -> str:
    digest = hashlib.sha256(b'[')
    for i, row in enumerate(rows):
        if i:
            digest.update(b',')
        digest.update(data._json_bytes([row.id, row.label, row.tokens]))
    digest.update(b']')
    return digest.hexdigest()


def _assemble(sources: dict[str, tuple[_Blocks, dict]], quotas: dict[str, int],
              stopped: _Stop) -> dict[str, DataBundle] | None:
    if stopped():
        return None
    vocab = data.build_vocab(row.tokens for blocks, _ in sources.values() for row in blocks['train'])
    vocab_sha = _vocab_digest(vocab)
    by_domain = {domain: {name: {row.tokens for row in sources[domain][0][name]} for name in _SPLITS}
                 for domain in _DOMAINS}
    # Rows are SST-2 splits, columns Amazon splits. Full texts only, before encoding.
    overlap = {left: {right: len(by_domain['sst2'][left] & by_domain['amazon'][right]) for right in _SPLITS}
               for left in _SPLITS}
    result = {}
    for domain, (blocks, source) in sources.items():
        splits, stats = {}, {}
        for name in _SPLITS:
            if stopped():
                return None
            rows = blocks[name]
            splits[name], summary = data._encode_split(data._groups(rows), rows, vocab, MAX_LEN)
            stats[name] = {
                **summary, 'ids': [row.id for row in rows],
                'normalized_sha256': _normalized_digest(rows), 'encoded_sha256': _encoded_digest(splits[name]),
            }
        metadata = {
            'stage': 'formal', 'domain': domain, 'source': source, 'protocol': _protocol(quotas),
            'splits': stats, 'vocab_sha256': vocab_sha, 'vocab_size': len(vocab),
            'cross_domain_overlap_sst2_by_amazon': deepcopy(overlap),
        }
        result[domain] = DataBundle(**splits, vocab_size=len(vocab), fingerprint=data._sha(data._json_bytes(metadata)),
                                    metadata=metadata, vocab=vocab)
    return None if stopped() else result


def prepare_formal_sources(sst2_path: str | Path, amazon_path: str | Path, *,
                           stopped: _Stop = _never_stop) -> dict[str, DataBundle] | None:
    """Prepare verified training-only SST-2/Amazon bundles; return None when stopped.

    Each domain has balanced train/internal-selection/calibration splits. Only
    the two train blocks contribute to their single shared vocabulary.
    """
    sst2 = _sst2_source(sst2_path, stopped)
    if sst2 is None or stopped():
        return None
    amazon = _amazon_source(amazon_path, quotas=_PER_LABEL, identity=_official_identities()['amazon'], stopped=stopped)
    if amazon is None or stopped():
        return None
    return _assemble(dict(zip(_DOMAINS, (sst2, amazon), strict=True)), _PER_LABEL, stopped)


def _hex_digest(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _same_json(actual: object, expected: object) -> bool:
    # Unlike Python equality this distinguishes bool and int in metadata.
    return data._json_bytes(actual) == data._json_bytes(expected)


def _keys(value: object, expected) -> bool:
    return type(value) is dict and set(value) == set(expected)


def _is_primitive_tree(value: object) -> bool:
    if type(value) is dict:
        return all(type(k) is str and _is_primitive_tree(v) for k, v in value.items())
    if type(value) is list:
        return all(_is_primitive_tree(v) for v in value)
    return type(value) in (str, int, bool, type(None))


def _verify_source(domain: str, source: dict, identities: dict[str, dict]) -> None:
    if type(source) is not dict:
        raise ValueError(f'Invalid PE8 formal {domain} source provenance')
    fixed = identities[domain]
    actual = dict(source)
    if domain == 'sst2':
        formal, eligible = (actual.pop(f'{key}_pool_ids_sha256') for key in ('formal', 'eligible'))
        if (not all(_keys(pool, _SPLITS) and all(map(_hex_digest, pool.values())) for pool in (formal, eligible))
            or any(formal[name] != eligible[name] for name in ('valid', 'calibration'))
            or formal['train'] == eligible['train']):
            raise ValueError('Invalid PE8 formal SST-2 pool digests')
    if not _same_json(actual, fixed):
        raise ValueError(f'Invalid PE8 formal {domain} source provenance')


def _verify_overlap(overlap: dict, quotas: dict[str, int]) -> None:
    if not _keys(overlap, _SPLITS) or not all(_keys(row, _SPLITS) for row in overlap.values()):
        raise ValueError('Invalid PE8 formal cross-domain overlap table')
    if (any(type(n) is not int or n < 0 for row in overlap.values() for n in row.values())
        or any(sum(overlap[name].values()) > 2 * quotas[name] for name in _SPLITS)
        or any(sum(row[name] for row in overlap.values()) > 2 * quotas[name] for name in _SPLITS)):
        raise ValueError('Invalid PE8 formal cross-domain overlap counts')


def _verify_split(domain: str, name: str, entry: dict, stats: dict, quota: int, vocab_size: int,
                  max_id: int, seen_ids: set[int]) -> DataSplit:
    prefix = f'PE8 formal {domain} {name}'
    if not _keys(entry, _FIELDS):
        raise ValueError(f'Invalid {prefix} tensor fields')
    n = 2 * quota
    for field, value in entry.items():
        shape = (n, MAX_LEN) if field in ('tokens', 'mask') else (n,)
        dtype = torch.bool if field == 'mask' else torch.long
        if (type(value) is not torch.Tensor or value.shape != shape or value.dtype != dtype
            or value.device.type != 'cpu' or value.layout != torch.strided or not value.is_contiguous()):
            raise ValueError(f'Invalid {prefix} {field} tensor')
    split = DataSplit(**entry)
    ids = split.ids.tolist()
    labels = split.labels.tolist()
    if (not _same_json(stats['ids'], ids) or ids != sorted(set(ids)) or not seen_ids.isdisjoint(ids)
        or ids[0] < (2 if domain == 'sst2' else 0) or ids[-1] > max_id
        or labels.count(0) != quota or labels.count(1) != quota
        or not _hex_digest(stats['normalized_sha256']) or stats['encoded_sha256'] != _encoded_digest(split)):
        raise ValueError(f'Invalid {prefix} IDs, labels or encoded digest')
    # NumPy operates on these already-validated CPU tensors without copies.
    tokens, mask = split.tokens.numpy(), split.mask.numpy()
    if (tokens.min() < 0 or tokens.max() >= vocab_size or not (mask == (tokens != data.PAD_ID)).all()
        or not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any()):
        raise ValueError(f'Invalid {prefix} token IDs or padding mask')
    valid = int(mask.sum())
    unknown = int((tokens == data.UNK_ID).sum())
    raw, truncated, truncated_rows = (stats[k] for k in ('raw_tokens', 'truncated_tokens', 'truncated_rows'))
    if (any(type(value) is not int for value in (raw, truncated, truncated_rows))
        or raw != valid + truncated or not 0 <= truncated_rows <= truncated
        or bool(truncated_rows) != bool(truncated) or truncated_rows > int(mask[:, -1].sum())):
        raise ValueError(f'Invalid {prefix} truncation counts')
    expected = {
        'rows': n, 'groups': n, 'label_counts': {'0': quota, '1': quota}, 'majority_label_rows': quota,
        'conflict_groups': 0, 'conflict_rows': 0, 'ids_sha256': _ids_digest(ids),
        'raw_tokens': raw, 'valid_tokens': valid, 'pad_tokens': n * MAX_LEN - valid, 'unknown_tokens': unknown,
        'oov_tokens': unknown, 'truncated_tokens': truncated, 'truncated_rows': truncated_rows, 'empty_rows': 0,
        'ids': ids, 'normalized_sha256': stats['normalized_sha256'], 'encoded_sha256': stats['encoded_sha256'],
    }
    if not _same_json(stats, expected):
        raise ValueError(f'Invalid {prefix} split statistics')
    seen_ids.update(ids)
    return split


def _restore(payload: dict, quotas: dict[str, int], identities: dict[str, dict]) -> dict[str, DataBundle]:
    try:
        if (not _keys(payload, ('version', 'domains', 'vocab')) or payload['version'] != VERSION
            or not _keys(payload['domains'], _DOMAINS)):
            raise ValueError('Wrong PE8 formal source cache version or domains')
        vocab = payload['vocab']
        if (type(vocab) is not dict or not 2 <= len(vocab) <= MAX_VOCAB_SIZE
            or any(type(k) is not str or not k or type(v) is not int for k, v in vocab.items())
            or vocab.get(data.PAD) != data.PAD_ID or vocab.get(data.UNK) != data.UNK_ID
            or sorted(vocab.values()) != list(range(len(vocab)))):
            raise ValueError('Invalid PE8 formal source cache vocabulary')
        vocab = dict(vocab)
        vocab_sha, protocol = _vocab_digest(vocab), _protocol(quotas)
        result, expected_overlap = {}, None
        for domain in _DOMAINS:
            entry = payload['domains'][domain]
            if not _keys(entry, ('metadata', 'fingerprint', 'splits')) or not _keys(entry['splits'], _SPLITS):
                raise ValueError(f'Malformed PE8 formal {domain} source cache entry')
            meta, fingerprint = entry['metadata'], entry['fingerprint']
            if (not _keys(meta, ('stage', 'domain', 'source', 'protocol', 'splits', 'vocab_sha256', 'vocab_size',
                                 'cross_domain_overlap_sst2_by_amazon'))
                or not _is_primitive_tree(meta) or not _keys(meta['splits'], _SPLITS)
                or meta['domain'] != domain or meta['stage'] != 'formal' or not _same_json(meta['protocol'], protocol)
                or type(meta['vocab_size']) is not int or meta['vocab_size'] != len(vocab)
                or meta['vocab_sha256'] != vocab_sha or not _hex_digest(fingerprint)
                or data._sha(data._json_bytes(meta)) != fingerprint):
                raise ValueError(f'Invalid PE8 formal {domain} source cache metadata or fingerprint')
            _verify_source(domain, meta['source'], identities)
            overlap = meta['cross_domain_overlap_sst2_by_amazon']
            _verify_overlap(overlap, quotas)
            if expected_overlap is not None and overlap != expected_overlap:
                raise ValueError('PE8 formal domains disagree on cross-domain overlap counts')
            expected_overlap = overlap
            total = sum(identities[domain]['official_label_counts'].values())
            max_id = total + (1 if domain == 'sst2' else -1)
            seen_ids: set[int] = set()
            splits = {name: _verify_split(domain, name, entry['splits'][name], meta['splits'][name],
                                           quotas[name], len(vocab), max_id, seen_ids) for name in _SPLITS}
            result[domain] = DataBundle(**splits, vocab_size=len(vocab), fingerprint=fingerprint,
                                        metadata=deepcopy(meta), vocab=vocab)
        return result
    except (KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError('Malformed PE8 formal source cache') from exc


def _snapshot(sources: dict[str, DataBundle], quotas: dict[str, int], identities: dict[str, dict]) -> dict:
    if (not _keys(sources, _DOMAINS) or not all(type(bundle) is DataBundle for bundle in sources.values())
        or not _same_json(sources['sst2'].vocab, sources['amazon'].vocab)
        or any(type(bundle.vocab_size) is not int or bundle.vocab_size != len(bundle.vocab)
               for bundle in sources.values())):
        raise ValueError('Expected SST-2 and Amazon bundles sharing one vocabulary')
    payload = {
        'version': VERSION, 'vocab': dict(sources['sst2'].vocab),
        'domains': {
            domain: {
                'metadata': deepcopy(bundle.metadata), 'fingerprint': bundle.fingerprint,
                'splits': {
                    name: {field: getattr(getattr(bundle, name), field).detach().cpu().clone() for field in _FIELDS}
                    for name in _SPLITS
                },
            }
            for domain, bundle in sources.items()
        },
    }
    _restore(payload, quotas, identities)
    return payload


def freeze_formal_sources(sources: dict[str, DataBundle]) -> dict:
    """Validate and copy into an independent primitive/CPU-tensor torch.save payload."""
    return _snapshot(sources, _PER_LABEL, _official_identities())


def thaw_formal_sources(payload: dict) -> dict[str, DataBundle]:
    """Validate and restore without raw I/O; tensors share storage with the payload.

    Use torch.load(..., weights_only=True, map_location='cpu'). Digests check
    consistency, not authenticity; bind fingerprints to a trusted run manifest.
    Full-text selection, vocabulary provenance and overlap were computed before
    truncation and cannot be independently recovered from encoded tensors.
    """
    return _restore(payload, _PER_LABEL, _official_identities())
