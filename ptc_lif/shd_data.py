"""Offline preprocessing for the Spiking Heidelberg Digits dataset (SHD)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from typing import TYPE_CHECKING, ClassVar
import zipfile
import zlib

import numpy as np
import torch

if TYPE_CHECKING:
    import h5py


_STEPS = 140
_CHANNELS = 700
_BIN_EDGES = np.arange(1, _STEPS + 1, dtype=np.float64) / 100
_PACKED_WIDTH = (_STEPS * _CHANNELS + 7) // 8
_VERSION = 1
_SPLIT_SEED = 2026
_INTS = np.dtype('<i8')  # Canonical representation for storage and hashing.


@dataclass(frozen=True, eq=False)
class SHDCache:
    """Packed binary inputs and original sample IDs for one official split.

    The array attributes are read-only. ``dropped_events`` counts all events
    outside the time window, before deduplication; samples are never removed.
    Test caches have empty split IDs; use ``range(len(cache.labels))``.
    """

    kind: str
    fingerprint: str
    labels: np.ndarray
    train_ids: np.ndarray
    val_ids: np.ndarray
    dropped_events: int
    _packed: np.ndarray = field(repr=False)
    steps: ClassVar[int] = _STEPS
    channels: ClassVar[int] = _CHANNELS

    def batch(
        self, ids: Sequence[int] | np.ndarray, device: torch.device | str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unpack requested IDs in order into float32 [T, B, C] and long [B]."""
        indices = _int_vector(ids, 'batch IDs')
        if np.any(indices >= len(self.labels)):
            raise IndexError(f'batch IDs must be in [0, {len(self.labels)})')
        bits = np.unpackbits(
            self._packed[indices], axis=1, count=self.steps * self.channels,
            bitorder='little',
        )
        currents = torch.from_numpy(bits.reshape(len(indices), self.steps, self.channels))
        currents = currents.to(device=device, dtype=torch.float32).transpose(0, 1)
        labels = torch.from_numpy(self.labels[indices]).to(device=device, dtype=torch.long)
        return currents, labels


def _check_kind(kind: str) -> None:
    if kind not in ('train', 'test'):
        raise ValueError(f"SHD kind must be 'train' or 'test', got {kind!r}")


def _int_vector(values: Sequence[int] | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or (array.size and array.dtype.kind not in 'iu'):
        raise ValueError(f'{name} must be a one-dimensional integer array')
    if np.any(array < 0) or np.any(array > np.iinfo(np.int64).max):
        raise ValueError(f'{name} must contain only nonnegative int64 values')
    return array.astype(np.int64, copy=False)


def _split(labels: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    if kind == 'test':
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(_SPLIT_SEED))
    validation = np.zeros(len(labels), dtype=bool)
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        if len(ids) > 1:
            # Nearest 15%, rounding half up; keep both splits represented
            # whenever the class has at least two samples.
            count = min(len(ids) - 1, max(1, (15 * len(ids) + 50) // 100))
            validation[rng.permutation(ids)[:count]] = True
    return np.flatnonzero(~validation).astype(np.int64), np.flatnonzero(validation).astype(np.int64)


def _pack_sample(times: Sequence[float] | np.ndarray, units: Sequence[int] | np.ndarray,
                 index: int) -> tuple[np.ndarray, int]:
    times = np.asarray(times)
    prefix = f'SHD sample {index}'
    if times.ndim != 1 or times.dtype.kind not in 'iuf' or not np.all(np.isfinite(times)):
        raise ValueError(f'{prefix}: times must be a one-dimensional array of finite seconds')
    units = _int_vector(units, f'{prefix}: units')
    if len(times) != len(units):
        raise ValueError(f'{prefix}: times and units must have the same length')
    if np.any(units >= _CHANNELS):
        raise ValueError(f'{prefix}: expected 0-based units in [0, {_CHANNELS}); 1-based units are not supported')

    # Compare to bin edges represented in the source precision. For example,
    # a float32 timestamp written as 1.4 falls exactly at the final edge.
    edges = _BIN_EDGES.astype(times.dtype, copy=False) if times.dtype.kind == 'f' else _BIN_EDGES
    inside = (times >= 0) & (times < edges[-1])
    bins = np.searchsorted(edges, times[inside], side='right')
    flat = np.zeros(_STEPS * _CHANNELS, dtype=np.uint8)
    flat[bins * _CHANNELS + units[inside]] = 1
    return np.packbits(flat, bitorder='little'), int(len(times) - np.count_nonzero(inside))


def _make_cache(kind: str, labels: np.ndarray, train_ids: np.ndarray, val_ids: np.ndarray,
                dropped_events: int, packed: np.ndarray) -> SHDCache:
    digest = hashlib.sha256(f'PTC-LIF SHD {_VERSION} {kind} {_STEPS} {_CHANNELS}\n'.encode('ascii'))
    digest.update(np.asarray(dropped_events, dtype=_INTS).tobytes())
    for array in (labels, train_ids, val_ids, packed):
        stored = np.ascontiguousarray(array, dtype=np.uint8 if array is packed else _INTS)
        digest.update(np.asarray(stored.size, dtype=_INTS).tobytes())
        digest.update(memoryview(stored))
        array.setflags(write=False)
    return SHDCache(kind, digest.hexdigest(), labels, train_ids, val_ids, dropped_events, packed)


def build_cache(
    samples: Iterable[tuple[Sequence[float] | np.ndarray, Sequence[int] | np.ndarray]],
    labels: Sequence[int] | np.ndarray,
    *,
    kind: str,
    output: Path | None = None,
) -> SHDCache:
    """Build from ordered ``(times_in_seconds, zero_based_units)`` pairs.

    Unit IDs are used unchanged (0–699) following the standard SHD layout;
    one-based data are not inferred or converted. If provided, ``output``
    must not already exist. Labels are nonnegative integers in sample order.
    """
    _check_kind(kind)
    if output is not None:
        output = Path(output)
        if os.path.lexists(output):
            raise FileExistsError(f'SHD cache already exists: {output}')
    labels = _int_vector(labels, 'SHD labels').copy()
    if not len(labels):
        raise ValueError('SHD labels must not be empty')
    packed = np.empty((len(labels), _PACKED_WIDTH), dtype=np.uint8)
    dropped_events = 0
    count = 0
    for count, (times, units) in enumerate(samples, start=1):
        if count > len(labels):
            raise ValueError('SHD sample count exceeds label count')
        packed[count - 1], dropped = _pack_sample(times, units, count - 1)
        dropped_events += dropped
    if count != len(labels):
        raise ValueError(f'SHD sample count ({count}) differs from label count ({len(labels)})')
    train_ids, val_ids = _split(labels, kind)
    cache = _make_cache(kind, labels, train_ids, val_ids, dropped_events, packed)
    if output is not None:
        _write_cache(output, cache)
    return cache


def _write_cache(output: Path, cache: SHDCache) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent, prefix=f'.{output.name}.', suffix='.tmp', delete=False,
        ) as temp:
            temp_path = Path(temp.name)
            np.savez_compressed(
                temp, version=_VERSION, kind=cache.kind, fingerprint=cache.fingerprint,
                labels=cache.labels.astype(_INTS, copy=False),
                train_ids=cache.train_ids.astype(_INTS, copy=False),
                val_ids=cache.val_ids.astype(_INTS, copy=False),
                dropped_events=cache.dropped_events, packed=cache._packed,
            )
            temp.flush()
            os.fsync(temp.fileno())
        # Publish atomically, without an existence-check/replace race. On
        # Windows rename fails if the destination exists; on POSIX link does.
        if os.name == 'nt':
            temp_path.rename(output)
        else:
            os.link(temp_path, output)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def load_cache(path: Path) -> SHDCache:
    """Read and verify an offline SHD cache without importing h5py."""
    path = Path(path)
    with path.open('rb') as file:
        try:
            archive = np.load(file, allow_pickle=False)
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise ValueError('expected an NPZ archive')
            with archive:
                version = archive['version'].item()
                if type(version) is not int or version != _VERSION:
                    raise ValueError(f'unsupported cache version: {version!r}')
                kind = archive['kind'].item()
                _check_kind(kind)
                fingerprint = archive['fingerprint'].item()
                dropped_events = archive['dropped_events'].item()
                if type(dropped_events) is not int or not 0 <= dropped_events <= np.iinfo(np.int64).max:
                    raise ValueError('invalid dropped event count')
                labels, train_ids, val_ids = (archive[name] for name in ('labels', 'train_ids', 'val_ids'))
                if any(array.dtype != _INTS or array.ndim != 1 or np.any(array < 0)
                       for array in (labels, train_ids, val_ids)):
                    raise ValueError('labels and split IDs must be one-dimensional nonnegative int64 arrays')
                packed = archive['packed']
                if not len(labels) or packed.dtype != np.uint8 or packed.shape != (len(labels), _PACKED_WIDTH):
                    raise ValueError('invalid sample count or packed spike dimensions')
            labels, train_ids, val_ids = (array.astype(np.int64, copy=False)
                                          for array in (labels, train_ids, val_ids))
            if not all(np.array_equal(a, b) for a, b in zip((train_ids, val_ids), _split(labels, kind))):
                raise ValueError(f'invalid sample splits for kind {kind!r}')
            cache = _make_cache(kind, labels, train_ids, val_ids, dropped_events, packed)
            if cache.fingerprint != fingerprint:
                raise ValueError('cache fingerprint does not match its contents')
            return cache
        except (ValueError, TypeError, KeyError, OSError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
            raise ValueError(f'Invalid SHD cache {path}: {exc}') from exc


def _load_existing(output: Path, kind: str) -> SHDCache:
    cache = load_cache(output)
    if cache.kind != kind:
        raise ValueError(f'Existing SHD cache {output} has kind {cache.kind!r}, expected {kind!r}')
    return cache


def _read_h5(h5: h5py.File, kind: str) -> SHDCache:
    times, units, labels = h5['spikes/times'], h5['spikes/units'], h5['labels']
    if any(getattr(dataset, 'ndim', None) != 1 for dataset in (times, units, labels)):
        raise ValueError('spikes/times, spikes/units and labels must be one-dimensional datasets')
    if not len(times) == len(units) == len(labels):
        raise ValueError('spikes/times, spikes/units and labels must have the same sample count')
    return build_cache(zip(times, units), labels[:], kind=kind)


def prepare_cache(source: Path, output: Path, *, kind: str) -> SHDCache:
    """Build from a local SHD .h5 or .h5.gz file, with no download.

    An existing valid cache of the requested kind is reused without reading
    the source (or checking that it matches). Choose a new output path if the
    source changes. Invalid or wrong-kind existing caches are never replaced.
    ``kind`` must match the official split of the supplied source.
    """
    _check_kind(kind)
    output = Path(output)
    if os.path.lexists(output):
        return _load_existing(output, kind)
    source = Path(source)
    name = source.name.lower()
    if not name.endswith(('.h5', '.h5.gz')):
        raise ValueError(f'SHD source must be a local .h5 or .h5.gz file: {source}')
    if not source.is_file():
        raise FileNotFoundError(f'Local SHD source not found or not a file: {source}')
    try:
        import h5py
    except ImportError as exc:
        raise ImportError('Building an SHD cache from .h5 or .h5.gz requires optional h5py. '
                          'An existing cache can be reused without h5py.') from exc
    try:
        if name.endswith('.gz'):
            # HDF5 requires random access; stage decompressed bytes on disk.
            with gzip.open(source, 'rb') as compressed, tempfile.TemporaryFile(mode='w+b') as raw:
                shutil.copyfileobj(compressed, raw, length=1024 * 1024)
                raw.seek(0)
                with h5py.File(raw, 'r') as h5:
                    cache = _read_h5(h5, kind)
        else:
            with h5py.File(source, 'r') as h5:
                cache = _read_h5(h5, kind)
    except (ValueError, TypeError, KeyError, OSError, EOFError, zlib.error) as exc:
        raise ValueError(f'Invalid SHD source {source}: {exc}') from exc
    try:
        _write_cache(output, cache)
    except FileExistsError:
        # Another builder published first. Do not replace its file.
        if os.path.lexists(output):
            return _load_existing(output, kind)
        raise
    return cache
