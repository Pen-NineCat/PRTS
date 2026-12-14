"""Versioned PE0–2 data preparation; this module never discovers other splits."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

DATA_VERSION = "pe0-2-glue-sst2-v1"
SPLIT_SEED = 20261207
MAX_LEN = 64
PILOT_SIZE = 8192
CALIBRATION_SIZE = 1024
MAX_VOCAB_SIZE = 16384
PAD, UNK = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1
OFFICIAL_TRAIN_SHA256 = "48eac26399f8456935f81dd9e3a745c1430adb6c62e233ccfe22db4a0d15d1d1"
OFFICIAL_TRAIN_LABEL_COUNTS = (29780, 37569)
OFFICIAL_TRAIN_ROWS = sum(OFFICIAL_TRAIN_LABEL_COUNTS)
_HEADER = b"sentence\tlabel"
_TOKEN_RE = re.compile(r"[^\W_]+|[^\s]")
_HASH_PREFIXES = {
    "valid": f"{SPLIT_SEED}\0",
    "pilot": f"{SPLIT_SEED}\0pilot\0",
    "calibration": f"{SPLIT_SEED}\0calibration\0",
}


@dataclass(frozen=True, slots=True)
class DataSplit:
    ids: Tensor
    tokens: Tensor
    mask: Tensor
    labels: Tensor


@dataclass(frozen=True, slots=True)
class DataBundle:
    train: DataSplit
    valid: DataSplit
    calibration: DataSplit
    vocab_size: int
    fingerprint: str
    metadata: dict
    vocab: dict[str, int]


@dataclass(frozen=True, slots=True)
class _Row:
    id: int
    tokens: tuple[str, ...]
    label: int


@dataclass(frozen=True, slots=True)
class _Group:
    key: bytes
    rows: list[_Row]
    labels: tuple[int, int]


def normalize(text: str) -> tuple[str, ...]:
    """NFKC, then casefold, then Unicode alphanumeric runs and single P/S chars.

    Underscore is punctuation; leftover combining marks and controls are
    separators, not tokens. The returned tuple is complete and untruncated.
    """
    return tuple(
        tok for tok in _TOKEN_RE.findall(unicodedata.normalize("NFKC", text).casefold())
        if tok[0].isalnum() or unicodedata.category(tok[0])[0] in "PS"
    )


def build_vocab(token_sequences: Iterable[Sequence[str]]) -> dict[str, int]:
    """Count untruncated training tokens; use Unicode code-point order for ties."""
    counts: Counter[str] = Counter()
    for tokens in token_sequences:
        counts.update(tokens)
    counts.pop(PAD, None)
    counts.pop(UNK, None)
    ranked = sorted(counts, key=lambda tok: (-counts[tok], tok))[:MAX_VOCAB_SIZE - 2]
    return {PAD: PAD_ID, UNK: UNK_ID, **{tok: i for i, tok in enumerate(ranked, start=2)}}


def _positive_int(name: str, value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _encode(tokens: Sequence[str], vocab: Mapping[str, int], max_len: int) -> list[int]:
    return [vocab.get(tok, UNK_ID) or UNK_ID for tok in tokens[:max_len]] or [UNK_ID]


def encode_tokens(
    tokens: Sequence[str], vocab: Mapping[str, int], *, max_len: int = MAX_LEN,
) -> tuple[list[int], list[bool]]:
    """Encode a normalized sequence with a frozen vocabulary; return IDs and mask."""
    _positive_int("max_len", max_len)
    ids = _encode(tokens, vocab, max_len)
    pad = max_len - len(ids)
    return ids + [PAD_ID] * pad, [True] * len(ids) + [False] * pad


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_source(path: str | Path, *, fixture: bool) -> tuple[list[_Row], str]:
    requested = Path(path)
    if requested.name.lower() in {"dev.tsv", "test.tsv"}:
        raise ValueError("dev.tsv and test.tsv are not training sources")
    if not fixture and requested.name != "train.tsv":
        raise ValueError("expected a user-specified original GLUE SST-2 train.tsv")
    source = requested.resolve(strict=True)
    if source.name.lower() in {"dev.tsv", "test.tsv"}:
        raise ValueError("dev.tsv and test.tsv are not training sources")
    if not fixture and source.name != "train.tsv":
        raise ValueError("the resolved source must also be named train.tsv")
    raw = source.read_bytes()
    lines = raw.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    if not lines or lines[0].removesuffix(b"\r") != _HEADER:
        raise ValueError("expected the exact TSV header 'sentence\\tlabel'")
    if not fixture and len(lines) - 1 != OFFICIAL_TRAIN_ROWS:
        raise ValueError(f"expected {OFFICIAL_TRAIN_ROWS:,} original GLUE SST-2 training rows")
    raw_sha = _sha(raw)
    if not fixture and raw_sha != OFFICIAL_TRAIN_SHA256:
        raise ValueError("SHA-256 mismatch: expected the original GLUE SST-2 train.tsv bytes")
    # Quotes in sentences are literal; this TSV has no CSV quoting or escape rules.
    rows = []
    counts = [0, 0]
    for line_no, line in enumerate(lines[1:], start=2):
        fields = line.removesuffix(b"\r").split(b"\t")
        if len(fields) != 2 or fields[1] not in {b"0", b"1"}:
            raise ValueError(f"TSV line {line_no}: expected one tab and a binary label (0 or 1)")
        try:
            tokens = normalize(fields[0].decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise ValueError(f"TSV line {line_no}: invalid UTF-8 sentence") from exc
        label = int(fields[1])
        rows.append(_Row(line_no, tokens, label))
        counts[label] += 1
    if not fixture and tuple(counts) != OFFICIAL_TRAIN_LABEL_COUNTS:
        raise ValueError(f"expected original GLUE SST-2 training label counts {OFFICIAL_TRAIN_LABEL_COUNTS}")
    return rows, raw_sha


def _groups(rows: Sequence[_Row]) -> list[_Group]:
    grouped: dict[tuple[str, ...], list[_Row]] = {}
    for row in rows:
        grouped.setdefault(row.tokens, []).append(row)
    result = []
    for tokens, members in grouped.items():
        positive = sum(row.label for row in members)
        result.append(_Group(_json_bytes(tokens), members, (len(members) - positive, positive)))
    return result


def _label_counts(groups: Sequence[_Group]) -> tuple[int, int]:
    return sum(g.labels[0] for g in groups), sum(g.labels[1] for g in groups)


def _select_prefix(
    groups: list[_Group], purpose: str, *, target: tuple[int, int], proper: bool = False,
) -> tuple[list[_Group], list[_Group]]:
    """Minimize sum of per-class relative errors exactly via integer comparison."""
    prefix = _HASH_PREFIXES[purpose].encode("utf-8")
    ordered = sorted(groups, key=lambda g: (hashlib.sha256(prefix + g.key).digest(), g.key))
    totals = _label_counts(groups)
    numerator, denominator = target
    # Cross-multiply by the constant product of participating class totals and
    # target denominator. A class absent from a fixture contributes zero.
    weights = (totals[1] or 1, totals[0] or 1)
    observed = [0, 0]
    best_len, best_score = 0, None
    limit = len(ordered) - int(proper)
    for i, group in enumerate(ordered[:limit], start=1):
        observed[0] += group.labels[0]
        observed[1] += group.labels[1]
        score = sum(
            abs(count * denominator - total * numerator) * weight
            for count, total, weight in zip(observed, totals, weights, strict=True)
        )
        if best_score is None or score < best_score:  # first (shortest) wins ties
            best_len, best_score = i, score
    return ordered[:best_len], ordered[best_len:]


def _sample(
    groups: list[_Group], purpose: str, size: int,
) -> tuple[list[_Group], tuple[int, int]]:
    total = sum(_label_counts(groups))
    target = (min(size, total), total)
    selected, _ = _select_prefix(groups, purpose, target=target)
    return selected, target


def _ordered_rows(groups: Sequence[_Group]) -> list[_Row]:
    return sorted((row for group in groups for row in group.rows), key=lambda row: row.id)


def _summary(groups: Sequence[_Group], rows: Sequence[_Row]) -> dict:
    counts = _label_counts(groups)
    conflicts = [g for g in groups if all(g.labels)]
    return {
        "rows": len(rows),
        "groups": len(groups),
        "label_counts": dict(zip(("0", "1"), counts, strict=True)),
        "majority_label_rows": max(counts),
        "conflict_groups": len(conflicts),
        "conflict_rows": sum(len(g.rows) for g in conflicts),
        "ids_sha256": _sha(_json_bytes([row.id for row in rows])),
    }


def _target_summary(
    selected: Sequence[_Group], pool: Sequence[_Group], target: tuple[int, int],
) -> dict:
    count, total = _label_counts(selected), _label_counts(pool)
    num, den = target
    return {
        "target_fraction": [num, den],
        # Actual minus target share of each class in the source pool (rational).
        "label_share_delta": {
            str(label): [count[label] * den - num * total[label], den * total[label]]
            if total[label] else None for label in (0, 1)
        },
    }


def _encode_split(
    groups: list[_Group], rows: list[_Row], vocab: Mapping[str, int], max_len: int,
) -> tuple[DataSplit, dict]:
    padded = []
    raw_count = valid_count = unknown_count = truncated_count = truncated_rows = empty_rows = 0
    for row in rows:
        encoded = _encode(row.tokens, vocab, max_len)
        kept, raw = len(encoded), len(row.tokens)
        raw_count += raw
        valid_count += kept
        unknown_count += encoded.count(UNK_ID)
        if raw > max_len:
            truncated_count += raw - max_len
            truncated_rows += 1
        empty_rows += raw == 0
        padded.append(encoded + [PAD_ID] * (max_len - kept))
    tokens = torch.tensor(padded, dtype=torch.long, device="cpu")
    split = DataSplit(
        ids=torch.tensor([row.id for row in rows], dtype=torch.long, device="cpu"),
        tokens=tokens,
        mask=tokens.ne(PAD_ID),
        labels=torch.tensor([row.label for row in rows], dtype=torch.long, device="cpu"),
    )
    summary = {
        **_summary(groups, rows),
        "raw_tokens": raw_count,
        "valid_tokens": valid_count,
        "pad_tokens": len(rows) * max_len - valid_count,
        "unknown_tokens": unknown_count,  # including the empty-sentence UNK
        "oov_tokens": unknown_count - empty_rows,
        "truncated_tokens": truncated_count,
        "truncated_rows": truncated_rows,
        "empty_rows": empty_rows,
    }
    return split, summary


def _prepare(
    path: str | Path, *, stage: str, max_len: int, pilot_size: int,
    calibration_size: int, fixture: bool,
) -> DataBundle:
    if stage not in ("pilot", "formal"):
        raise ValueError("stage must be 'pilot' or 'formal'")
    for name, value in (("max_len", max_len), ("pilot_size", pilot_size), ("calibration_size", calibration_size)):
        _positive_int(name, value)
    rows, raw_sha = _read_source(path, fixture=fixture)
    groups = _groups(rows)
    if len(groups) < 2:
        raise ValueError("need at least two distinct normalized text groups for train/validation")
    valid_groups, internal_groups = _select_prefix(groups, "valid", target=(1, 10), proper=True)
    pilot_groups, pilot_target = _sample(internal_groups, "pilot", pilot_size)
    calibration_groups, calibration_target = _sample(pilot_groups, "calibration", calibration_size)

    train_groups = pilot_groups if stage == "pilot" else internal_groups
    train_rows = _ordered_rows(train_groups)
    vocab = build_vocab(row.tokens for row in train_rows)
    train, train_meta = _encode_split(train_groups, train_rows, vocab, max_len)
    valid, valid_meta = _encode_split(valid_groups, _ordered_rows(valid_groups), vocab, max_len)
    calibration, calibration_meta = _encode_split(
        calibration_groups, _ordered_rows(calibration_groups), vocab, max_len,
    )
    metadata = {
        "protocol": {
            "version": DATA_VERSION,
            "normalization": "NFKC then casefold; Unicode alphanumeric runs or individual P/S",
            "token_regex": _TOKEN_RE.pattern,
            "unicode_database": unicodedata.unidata_version,
            "group_key": "compact JSON array of full tokens, literal Unicode, UTF-8",
            "hash_prefixes": dict(_HASH_PREFIXES),
            "group_order": "SHA-256(prefix UTF-8 + key bytes), then key bytes",
            "prefix_rule": "minimize sum of absolute per-class share deviations; shorter wins ties",
            "row_order": "ascending physical TSV line number (header line 1)",
            "vocab_order": "PAD=0 UNK=1, count descending then Unicode code-point order",
            "max_vocab_size": MAX_VOCAB_SIZE,
            "encoding": "truncate right then pad right; empty to one valid UNK",
            "ids_sha256": "SHA-256 of sorted IDs as a compact JSON array",
        },
        "stage": stage,
        "config": {"max_len": max_len, "pilot_size": pilot_size, "calibration_size": calibration_size},
        "source": {
            "kind": "synthetic fixture" if fixture else "GLUE SST-2 original train.tsv",
            "raw_sha256": raw_sha,
            **_summary(groups, rows),
        },
        "internal_train": _summary(internal_groups, _ordered_rows(internal_groups)),
        "internal_valid_target": _target_summary(valid_groups, groups, (1, 10)),
        "pilot_pool": {
            **_summary(pilot_groups, _ordered_rows(pilot_groups)),
            **_target_summary(pilot_groups, internal_groups, pilot_target),
        },
        "calibration_target": _target_summary(calibration_groups, pilot_groups, calibration_target),
        "splits": {"train": train_meta, "valid": valid_meta, "calibration": calibration_meta},
        "vocab_sha256": _sha(_json_bytes(list(vocab))),  # token array in ID order
        "vocab_size": len(vocab),
    }
    return DataBundle(train, valid, calibration, len(vocab), _sha(_json_bytes(metadata)), metadata, vocab)


def prepare(
    path: str | Path, *, stage: str = "pilot", max_len: int = MAX_LEN,
    pilot_size: int = PILOT_SIZE, calibration_size: int = CALIBRATION_SIZE,
    allow_fixture: bool = False,
) -> DataBundle:
    """Prepare an explicitly supplied official train.tsv, with no split discovery.

    Official inputs require the original basename, header, shape and SHA-256.
    Use ``prepare_fixture`` (or opt in explicitly here) only for
    synthetic unit/integration examples; production callers omit the opt-in.
    """
    if type(allow_fixture) is not bool:
        raise ValueError("allow_fixture must be a boolean")
    if allow_fixture:
        return prepare_fixture(
            path, stage=stage, max_len=max_len, pilot_size=pilot_size, calibration_size=calibration_size,
        )
    return _prepare(
        path, stage=stage, max_len=max_len, pilot_size=pilot_size,
        calibration_size=calibration_size, fixture=False,
    )


def prepare_fixture(
    path: str | Path, *, stage: str = "pilot", max_len: int = MAX_LEN,
    pilot_size: int = PILOT_SIZE, calibration_size: int = CALIBRATION_SIZE,
) -> DataBundle:
    """Independent synthetic-fixture entry point; use no official held-out data."""
    return _prepare(
        path, stage=stage, max_len=max_len, pilot_size=pilot_size,
        calibration_size=calibration_size, fixture=True,
    )
