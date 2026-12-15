"""Shared byte-level language-model constants and split type."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = 3
VOCAB_SIZE = 259
WINDOW_LEN = 64
TARGET_STRIDE = 32
BATCH_SIZE = 64
CALIB_WINDOWS = 512


@dataclass(frozen=True)
class ByteLMSplit:
    name: str
    inputs: Tensor
    targets: Tensor
    valid_mask: Tensor
    target_mask: Tensor
    work_names: tuple[str, ...]
    work_window_counts: tuple[int, ...]
