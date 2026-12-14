"""Freeze B3 code and read-only B1/B2 inputs without opening the official test cache."""

import argparse
import hashlib
import os
from pathlib import Path
import platform
import sys

from .shd import _bind, _output_lock, _read_json

ROOT = Path(__file__).resolve().parents[1]
FREEZE = Path('results/shd-b3/freeze.json')
TRAIN = Path('data/shd_train.npz')
B1 = Path('results/shd')
B2_REPLAY = Path('results/shd-replay')
B2_MAGNITUDE = Path('results/shd-magnitude')
SEEDS = tuple(range(10))
CAL_SEEDS = (100, 101, 102)

_B1_PROTOCOL = ('training-data.json', 'formal-plan.json', 'formal-complete.json')
_B1_POLARITY = tuple(f'formal/polarity_gain4_seed{s}/{name}' for s in SEEDS
                     for name in ('latest.pt', 'status.json'))
_B1_PILOT = ('pilot-complete.json', 'pilot-selection.json', *(
    f'pilot/event_gain4_seed{s}/{name}' for s in CAL_SEEDS
    for name in ('latest.pt', 'status.json')))
_B1_TEST = ('test-set.json', 'test-summary.json', *(
    f'formal/{kind}_gain4_seed{s}/test.json' for s in SEEDS for kind in ('polarity', 'event')))
_B2_REPLAY = ('replay-plan.json', 'replay-summary.json', *(f'seed{s}.json' for s in SEEDS))
_B2_MAGNITUDE = ('input-sha256.json', 'magnitude-plan.json', 'magnitude-complete.json',
                 'validation-gate.json', 'test-set.json', 'test-summary.json', *(
    f'formal/magnitude_gain4_seed{s}/test.json' for s in SEEDS))
_CODE = ('SHD_B3_实验任务.md', 'pyproject.toml', 'uv.lock', '.python-version',
         'ptc_lif/__init__.py', 'ptc_lif/neuron.py', 'ptc_lif/replay.py',
         'ptc_lif/shd.py', 'ptc_lif/shd_data.py', 'ptc_lif/shd_train.py', 'ptc_lif/shd_power.py',
         'ptc_lif/shd_replay.py', 'ptc_lif/shd_magnitude.py',
         'ptc_lif/shd_b3_freeze.py', 'ptc_lif/shd_b3_replay.py', 'ptc_lif/shd_b3_probe.py',
         'ptc_lif/shd_b3_magnitude.py', 'ptc_lif/shd_b3_gate.py',
         'tests/test_shd_b3_replay.py', 'tests/test_shd_b3_probe.py',
         'tests/test_shd_b3_magnitude.py', 'tests/test_shd_b3_gate.py')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _portable(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def _directory(path, files):
    return {'path': _portable(path), 'sha256': {file: sha256(path / file) for file in files}}


def require_disjoint(out, *inputs):
    out = Path(out).resolve()
    for candidate in inputs:
        path = Path(candidate).resolve()
        if out == path or out in path.parents or path in out.parents:
            raise ValueError(f'output {out} overlaps read-only input {path}')


def _require(directory, files, path):
    if directory['path'] != _portable(path):
        raise ValueError(f'frozen path mismatch for {path}')
    for relative in files:
        if directory['sha256'][relative] != sha256(path / relative):
            raise ValueError(f'frozen SHA-256 mismatch for {path / relative}')


def verify_freeze(path, *, stage, cache=None, b1=B1, b2_replay=B2_REPLAY,
                  b2_magnitude=B2_MAGNITUDE):
    """Verify a stage's code and data inputs; never open official test data here."""
    stamp = _read_json(path)
    if stamp['schema'] != 1:
        raise ValueError('unsupported B3 freeze schema')
    if stage not in ('replay', 'magnitude', 'test', 'all'):
        raise ValueError(f'invalid B3 verification stage: {stage}')
    b1, b2_replay, b2_magnitude = map(Path, (b1, b2_replay, b2_magnitude))
    _require(stamp['code'], _CODE, ROOT)
    frozen_cache = stamp['train_cache']
    cache = ROOT / frozen_cache['path'] if cache is None else Path(cache)
    if _portable(cache) != frozen_cache['path'] or sha256(cache) != frozen_cache['sha256']:
        raise ValueError('train cache does not match the frozen B1 cache and SHA-256')
    b1_files = _B1_PROTOCOL
    if stage in ('replay', 'all'):
        b1_files += _B1_POLARITY
        _require(stamp['b2_replay'], _B2_REPLAY, b2_replay)
    if stage in ('magnitude', 'test', 'all'):
        b1_files += _B1_PILOT
    if stage in ('test', 'all'):
        b1_files += _B1_TEST
        _require(stamp['b2_magnitude'], _B2_MAGNITUDE, b2_magnitude)
    _require(stamp['b1'], b1_files, b1)
    return stamp


def _environment():
    import numpy as np
    import torch

    return {'python': platform.python_version(), 'torch': torch.__version__,
            'cuda_build': torch.version.cuda, 'numpy': np.__version__,
            'os': sys.platform,
            'cuda_device': torch.cuda.get_device_name() if torch.cuda.is_available() else None}


def freeze(path, *, cache, b1, b2_replay, b2_magnitude):
    cache, b1, b2_replay, b2_magnitude = map(Path, (cache, b1, b2_replay, b2_magnitude))
    require_disjoint(path.parent, b1, b2_replay, b2_magnitude, cache, ROOT / 'ptc_lif')
    old_b1 = _read_json(b2_magnitude / 'input-sha256.json')['b1']
    stamp = {
        'schema': 1, 'code': _directory(ROOT, _CODE), 'environment': _environment(),
        'b1': _directory(b1, (*_B1_PROTOCOL, *_B1_POLARITY, *_B1_PILOT, *_B1_TEST)),
        'b2_replay': _directory(b2_replay, _B2_REPLAY),
        'b2_magnitude': _directory(b2_magnitude, _B2_MAGNITUDE),
        'train_cache': {'path': _portable(cache), 'sha256': sha256(cache)},
    }
    for file, digest in stamp['b1']['sha256'].items():
        if old_b1[file] != digest:
            raise ValueError(f'B1 input differs from its archived B2 fingerprint: {file}')
    replay_plan = _read_json(b2_replay / 'replay-plan.json')
    for seed in SEEDS:
        file = f'formal/polarity_gain4_seed{seed}/latest.pt'
        if replay_plan['checkpoint_sha256_by_seed'][str(seed)] != stamp['b1']['sha256'][file]:
            raise ValueError(f'B1 checkpoint differs from its B2 replay fingerprint: {file}')
    with _output_lock(path.parent):
        _bind(path, stamp)
    return stamp


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('create', 'verify'))
    parser.add_argument('--freeze', type=Path, default=FREEZE)
    parser.add_argument('--cache', type=Path, default=TRAIN)
    parser.add_argument('--b1', type=Path, default=B1)
    parser.add_argument('--b2-replay', type=Path, default=B2_REPLAY)
    parser.add_argument('--b2-magnitude', type=Path, default=B2_MAGNITUDE)
    args = parser.parse_args(argv)
    bindings = dict(cache=args.cache, b1=args.b1, b2_replay=args.b2_replay,
                    b2_magnitude=args.b2_magnitude)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    try:
        if args.command == 'create':
            freeze(args.freeze, **bindings)
        verify_freeze(args.freeze, stage='all', **bindings)
        print(f'B3 freeze verified: {args.freeze} SHA-256 {sha256(args.freeze)}', flush=True)
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.exit(1, f'SHD B3 freeze: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
