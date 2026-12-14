"""Exact, descriptive collisions among observed token/position types."""

from __future__ import annotations

from collections import Counter
from typing import TypedDict

import numpy as np
import torch
from torch import Tensor

from .data import PAD_ID


class CollisionReport(TypedDict):
    denominator: int
    event_colliding_types: int
    event_collision_groups: int
    event_collision_pairs: int
    signed_collision_groups: int
    signed_collision_pairs: int
    event_pairs_split_by_sign: int
    positions_with_event_collisions: int
    positions_with_signed_collisions: int


class CollisionSummary(TypedDict):
    type_count: int
    token_occurrences: int
    slots: list[CollisionReport]
    joint: CollisionReport


_TOKEN_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _pairs(n: int) -> int:
    return n * (n - 1) // 2


class Codebook:
    """Collect exact codes once per observed (zero-based position, token ID).

    Inputs are read-only and detached; the persistent state is packed CPU bytes.
    PAD and masked entries are ignored; UNK is the ordinary token ID 1.
    """

    def __init__(self) -> None:
        self._shape: tuple[int, int] | None = None  # (slots, channels)
        self._codes: dict[int, dict[int, bytes]] = {}
        self._token_occurrences = 0

    @torch.no_grad()
    def add(self, ids: Tensor, valid: Tensor, codes: Tensor) -> None:
        """Add [B,L] IDs and mask with [T,B,L,C] exact ternary codes.

        T and C must stay fixed across calls. A malformed batch or a changed
        code for an already-seen type raises ValueError without adding the batch.
        """
        if ids.ndim != 2 or ids.dtype not in _TOKEN_DTYPES:
            raise ValueError("ids must be an integer tensor [B,L]")
        if valid.shape != ids.shape or valid.dtype != torch.bool:
            raise ValueError("valid must be a boolean tensor [B,L] matching ids")
        if codes.ndim != 4 or codes.shape[1:3] != ids.shape or min(codes.shape[0], codes.shape[3]) <= 0:
            raise ValueError("codes must have shape [T,B,L,C] matching ids, with T and C positive")
        if ids.device != valid.device or ids.device != codes.device:
            raise ValueError("ids, valid and codes must have the same device")
        if not (codes.is_floating_point() or codes.dtype in _TOKEN_DTYPES):
            raise ValueError("codes must be real-valued ternary data")
        shape = (codes.shape[0], codes.shape[3])
        if self._shape is not None and shape != self._shape:
            raise ValueError("codes must have the same (T,C) as previous batches")

        rows, positions = (valid & ids.ne(PAD_ID)).nonzero(as_tuple=True)
        if rows.numel():
            selected = codes.permute(1, 2, 0, 3)[rows, positions]
            # Check before narrowing to int8: neither fractional values nor
            # NaNs/Inf may silently become a different ternary value.
            ternary = (selected == 0) | (selected == 1)
            if codes.dtype != torch.uint8:
                ternary.logical_or_(selected == -1)
            if not ternary.all().item():
                raise ValueError("valid non-PAD codes must be exactly -1, 0 or +1")
            values = selected.to(device="cpu", dtype=torch.int8).numpy()
            n_channels = shape[1]
            packed = np.empty((rows.numel(), 2, shape[0], (n_channels + 7) // 8), dtype=np.uint8)
            # (event bit, negative bit) determines the exact ternary value.
            # Pack each slot independently so its fixed zero padding never
            # changes the full-code or per-slot equality relation.
            packed[:, 0] = np.packbits(values != 0, axis=-1)
            packed[:, 1] = np.packbits(values < 0, axis=-1)
            token_ids = ids[rows, positions].tolist()
            pending: dict[int, dict[int, bytes]] = {}
            for pos, token, bits in zip(positions.tolist(), token_ids, packed, strict=True):
                code = bits.tobytes()
                previous = self._codes[pos].get(token) if pos in self._codes else None
                if previous is None:
                    new_codes = pending.setdefault(pos, {})
                    previous = new_codes.setdefault(token, code)
                if code != previous:
                    raise ValueError(f"conflicting codes for repeated type (position={pos}, token_id={token})")
            for pos, new_codes in pending.items():
                self._codes.setdefault(pos, {}).update(new_codes)

        self._shape = shape
        self._token_occurrences += rows.numel()

    def _report(self, plane_bytes: int, step_bytes: int, slot: int | None) -> CollisionReport:
        report: CollisionReport = {
            "denominator": 0,
            "event_colliding_types": 0,
            "event_collision_groups": 0,
            "event_collision_pairs": 0,
            "signed_collision_groups": 0,
            "signed_collision_pairs": 0,
            "event_pairs_split_by_sign": 0,
            "positions_with_event_collisions": 0,
            "positions_with_signed_collisions": 0,
        }
        start = 0 if slot is None else slot * step_bytes
        stop = plane_bytes if slot is None else start + step_bytes
        for types in self._codes.values():
            if len(types) < 2:
                continue
            report["denominator"] += _pairs(len(types))
            event_groups: Counter[bytes] = Counter()
            signed_groups: Counter[bytes] = Counter()
            # Work a position at a time. Each type contributes once to each
            # partition; no pair is enumerated, and hash lookup still checks
            # the complete bytes for exact equality.
            for code in types.values():
                event_key = code[start:stop]
                signed_key = code if slot is None else event_key + code[plane_bytes + start:plane_bytes + stop]
                event_groups[event_key] += 1
                signed_groups[signed_key] += 1
            has_event_collision = has_signed_collision = False
            for size in event_groups.values():
                if size >= 2:
                    report["event_colliding_types"] += size
                    report["event_collision_groups"] += 1
                    report["event_collision_pairs"] += _pairs(size)
                    has_event_collision = True
            for size in signed_groups.values():
                if size >= 2:
                    report["signed_collision_groups"] += 1
                    report["signed_collision_pairs"] += _pairs(size)
                    has_signed_collision = True
            report["positions_with_event_collisions"] += has_event_collision
            report["positions_with_signed_collisions"] += has_signed_collision
        report["event_pairs_split_by_sign"] = report["event_collision_pairs"] - report["signed_collision_pairs"]
        return report

    def summarize(self) -> CollisionSummary:
        """Return counts for observed types, zero-based slots, and the full joint code.

        Each report's denominator sums choose(n, 2) over positions, with n the
        number of observed distinct token IDs there. Event collisions match |S|
        and signed collisions match S, always at the same position. Collision
        groups have at least two types; event_colliding_types sums their sizes
        for |S|. Of the event-colliding pairs, signed_collision_pairs remain
        identical and event_pairs_split_by_sign no longer match. Joint equality
        requires exact equality across every slot; the reports describe this
        codebook only and do not assume independent pairs or slots.
        """
        steps, channels = self._shape or (0, 0)
        step_bytes = (channels + 7) // 8
        plane_bytes = steps * step_bytes
        return {
            "type_count": sum(map(len, self._codes.values())),
            "token_occurrences": self._token_occurrences,
            "slots": [self._report(plane_bytes, step_bytes, slot) for slot in range(steps)],
            "joint": self._report(plane_bytes, step_bytes, None),
        }
