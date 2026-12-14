"""Frozen PA1 design constants, fitting-source provenance, and job definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import torch
from polarenc.data import OFFICIAL_TRAIN_SHA256, prepare
from polarenc.runner import device_record

from .fixtures import ARMS, arm_id
from .model import PAClassifier

VERSION = 'pa1-sst2-fp32-v1'
SEEDS = (100, 101)
DOSES = (0.05, 0.20, 0.50)
TIMING_SECONDS = 1_800
PILOT_SECONDS = 57_600
FORMAL_SECONDS = 345_600  # used only for cost estimation, never for training here
CHECKPOINT_EVERY = 32

_REPO = Path(__file__).resolve().parents[2]
_SOURCES = (
    'PolarAttention/polarattn/__init__.py',
    'PolarAttention/polarattn/attention.py',
    'PolarAttention/polarattn/auditing.py',
    'PolarAttention/polarattn/fixtures.py',
    'PolarAttention/polarattn/model.py',
    'PolarAttention/polarattn/pilot.py',
    'PolarAttention/polarattn/pilot_gate.py',
    'PolarAttention/polarattn/pilot_protocol.py',
    'PolarAttention/polarattn/pilot_timing.py',
    'PolarEncoder/polarenc/__init__.py',
    'PolarEncoder/polarenc/data.py',
    'PolarEncoder/polarenc/model.py',
    'PolarEncoder/polarenc/runner.py',
)
_ENV = ('.python-version', 'pyproject.toml', 'uv.lock')


@dataclass(frozen=True, slots=True)
class PilotJob:
    seed: int
    qk_mode: str
    mapping: str
    regularizer: float
    epochs: int = field(default=4, kw_only=True)
    steps: int = field(default=4, init=False)
    width: int = field(default=128, init=False)
    heads: int = field(default=4, init=False)
    max_len: int = field(default=64, init=False)
    ff_width: int = field(default=256, init=False)
    batch_size: int = field(default=64, init=False)

    def __post_init__(self):
        if type(self.seed) is not int or self.seed not in SEEDS or self.regularizer not in DOSES or self.epochs != 4:
            raise ValueError('PA1 job must use a frozen pilot seed, regularizer and four epochs')
        arm_id(self.qk_mode, self.mapping)

    def model(self, vocab_size: int) -> PAClassifier:
        return PAClassifier(vocab_size, qk_mode=self.qk_mode, mapping=self.mapping, steps=self.steps,
                            width=self.width, heads=self.heads, max_len=self.max_len, ff_width=self.ff_width)


def canonical(record) -> bytes:
    return json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(record) -> str:
    return hashlib.sha256(canonical(record)).hexdigest()


def file_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            sha.update(chunk)
    return sha.hexdigest()


def runtime_binding(device: torch.device) -> dict:
    return {'protocol': VERSION, 'device': device_record(device),
            'source_sha256': {p: file_sha256(_REPO / p) for p in _SOURCES},
            'environment_sha256': {p: file_sha256(_REPO / p) for p in _ENV}}


def fitting_data(train_path: Path):
    # This entry never accepts an archive, a dataset discovery directory, or a
    # fixture flag. PE's official loader authoritatively checks the raw bytes.
    if Path(train_path).name != 'train.tsv':
        raise ValueError('PA1 takes only the original official train.tsv')
    data = prepare(train_path, stage='pilot')
    if data.metadata['source']['raw_sha256'] != OFFICIAL_TRAIN_SHA256:
        raise ValueError('PA1 requires the original official train.tsv bytes')
    return data


def _tensor_record(t: torch.Tensor) -> dict:
    array = t.detach().contiguous().cpu().numpy()
    return {'shape': list(t.shape), 'dtype': str(t.dtype),
            'sha256': hashlib.sha256(memoryview(array).cast('B')).hexdigest()}


def data_binding(data) -> dict:
    splits = {}
    row_ids = {}
    for name in ('train', 'valid', 'calibration'):
        split = getattr(data, name)
        splits[name] = {key: _tensor_record(getattr(split, key)) for key in ('ids', 'tokens', 'mask', 'labels')}
        row_ids[name] = set(split.ids.tolist())
        if not torch.isfinite(split.labels).all().item() or not ((split.labels == 0) | (split.labels == 1)).all().item():
            raise ValueError('nonbinary fitting labels')
        splits[name]['class_counts'] = torch.bincount(split.labels, minlength=2).tolist()
    if row_ids['train'] & row_ids['valid'] or not row_ids['calibration'] <= row_ids['train']:
        raise ValueError('calibration must be in the pilot fitting split and disjoint from internal validation')
    return {'dataset_sha256': data.fingerprint, 'metadata': data.metadata,
            'vocab_sha256': digest(data.vocab), 'vocab_size': data.vocab_size, 'tensors': splits,
            'formal_train_rows_for_cost_only': data.metadata['internal_train']['rows']}


def initialization_binding(vocab_size: int) -> dict:
    """Verify same named continuous parameters and quantify hard-arm overhead."""
    fingerprints, expected_param_n = {}, None
    for seed in SEEDS:
        baseline, hard_only = None, None
        for mode, mapping in ARMS:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                model = PilotJob(seed, mode, mapping, DOSES[0]).model(vocab_size)
            shared, qk = {}, {}
            for name, tensor in model.state_dict().items():
                target = qk if name.startswith(('block.attn.q_quantizer.', 'block.attn.k_quantizer.')) else shared
                target[name] = _tensor_record(tensor)
            if baseline is None:
                baseline, hard_only = shared, qk
                n = sum(p.numel() for p in model.parameters())
                if expected_param_n is not None and expected_param_n != n:
                    raise ValueError('initial parameter counts differ across paired seeds')
                expected_param_n = n
            n = sum(p.numel() for p in model.parameters())
            expected = expected_param_n - (32 if mode == 'continuous' else 0)
            if shared != baseline or qk != ({} if mode == 'continuous' else hard_only) or n != expected:
                raise ValueError(f'paired initial tensors or parameter budget disagree at {seed}/{mode}/{mapping}')
        fingerprints[str(seed)] = {'common_sha256': digest(baseline), 'qk_sha256': digest(hard_only)}
    return {'by_seed': fingerprints, 'discrete_parameters': expected_param_n}
