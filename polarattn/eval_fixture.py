"""Tiny synthetic benchmark. Only the authorized evaluation process loads rows."""

from __future__ import annotations

import hashlib
import json

import torch
from polarenc.data import encode_tokens, normalize


def _raw_rows() -> tuple[tuple[int, str, int], ...]:
    return (
        (901, 'warm example', 1),
        (902, 'cold', 0),
        (903, '', 0),
        (904, 'warm mystery light', 1),
        (905, 'haze punctuation!', 0),
    )


def load_panel(expected_sha256: str, *, vocab: dict[str, int], max_len: int):
    rows = _raw_rows()
    raw = json.dumps(rows, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('synthetic holdout members do not match the precommitted hash')
    encoded = [encode_tokens(normalize(text), vocab, max_len=max_len) for _, text, _ in rows]
    return ([(key, label) for key, _, label in rows],
            torch.tensor([ids for ids, _ in encoded], dtype=torch.long),
            torch.tensor([mask for _, mask in encoded], dtype=torch.bool))
