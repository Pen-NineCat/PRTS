"""Deterministic PA0/E0 classification fitting inputs; no evaluation rows."""

from __future__ import annotations

import hashlib
import json

import torch

from polarenc.data import DataBundle, DataSplit, build_vocab, encode_tokens, normalize

FIXTURE_VERSION = 'pa0-e0-classification-v1'
MAX_LEN = 8
SEEDS = (700, 701)
ARMS = (
    ('signed', 'pow2_l1'), ('signed', 'max_gap2'), ('signed', 'softmax'),
    ('magnitude', 'pow2_l1'), ('magnitude', 'max_gap2'), ('magnitude', 'softmax'),
    ('binary', 'pow2_l1'), ('binary', 'max_gap2'), ('continuous', 'softmax'),
)
# Commitment supplied by the separately implemented synthetic scorer.
HOLDOUT_SHA256 = '78754881bdc63febe9a1299d386b31960ab76ffc67831aa00f63aa439b0723c3'

# Calibration and updates are disjoint assignments from this one train pool.
_TRAIN_POOL = (
    (101, 'warm light', 1),
    (102, 'cold haze', 0),
    (103, 'light', 1),
    (104, 'warm', 1),
    (105, 'cold light', 0),
    (106, 'haze', 0),
    (107, 'haze warm', 1),
)
_CALIBRATION_IDS = frozenset({104, 105, 106, 107})
_VALIDATION = (
    (201, 'warm haze', 1),
    (202, 'cold', 0),
    (203, 'light warm', 1),
    (204, 'storm cold', 0),  # train-vocabulary OOV
    (205, '', 0),           # empty sequence -> one valid UNK
    (206, 'light cold', 1),
)


def arm_id(qk_mode: str, mapping: str) -> str:
    if (qk_mode, mapping) not in ARMS:
        raise ValueError(f'Not a PA0/E0 arm: {qk_mode!r}, {mapping!r}')
    return f'{qk_mode}-{mapping}'


def _digest(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                         allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _split(rows, vocab: dict[str, int]) -> DataSplit:
    tokens, masks = zip(*(encode_tokens(normalize(text), vocab, max_len=MAX_LEN)
                         for _, text, _ in rows), strict=True)
    return DataSplit(
        ids=torch.tensor([row[0] for row in rows], dtype=torch.long, device='cpu'),
        tokens=torch.tensor(tokens, dtype=torch.long, device='cpu'),
        mask=torch.tensor(masks, dtype=torch.bool, device='cpu'),
        labels=torch.tensor([row[2] for row in rows], dtype=torch.long, device='cpu'),
    )


def fit_fixture() -> DataBundle:
    """Build fresh CPU tensors with the vocabulary fitted only to the train pool."""
    train = tuple(row for row in _TRAIN_POOL if row[0] not in _CALIBRATION_IDS)
    calibration = tuple(row for row in _TRAIN_POOL if row[0] in _CALIBRATION_IDS)
    vocab = build_vocab(normalize(text) for _, text, _ in _TRAIN_POOL)
    metadata = {
        'version': FIXTURE_VERSION,
        'max_len': MAX_LEN,
        'pool_ids': [row[0] for row in _TRAIN_POOL],
        'assignments': {'train': [row[0] for row in train],
                        'calibration': [row[0] for row in calibration],
                        'valid': [row[0] for row in _VALIDATION]},
        'raw_rows_sha256': _digest({'train_pool': _TRAIN_POOL, 'valid': _VALIDATION}),
        'vocab_sha256': _digest(vocab),
    }
    return DataBundle(train=_split(train, vocab), valid=_split(_VALIDATION, vocab),
                      calibration=_split(calibration, vocab), vocab_size=len(vocab),
                      fingerprint=_digest(metadata), metadata=metadata, vocab=vocab)
