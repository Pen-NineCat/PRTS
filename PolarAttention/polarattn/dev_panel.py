"""Explicit PA2 dev member I/O, inference, and raw row metrics. No archive discovery."""

from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path
from zipfile import ZipFile

import torch
from polarenc.data import OFFICIAL_TRAIN_SHA256, _read_source, encode_tokens, normalize

from .auditing import _merge_counts, _merge_quantizer, _plain, _ROW_ARRAYS
from .formal_state import require
from .pilot_protocol import _tensor_record

MEMBER = 'SST-2/dev.tsv'
OVERLAP = 'exact equality of full normalized token sequences against formal train IDs only'


def _read_member(archive: Path, registry: dict) -> bytes:
    require(registry['member'] == MEMBER and archive.suffix.lower() == '.zip',
            'explicit SST-2 ZIP and the committed dev member are required')
    with ZipFile(archive, 'r') as package:
        matches = [member for member in package.infolist() if member.filename == MEMBER]
        require(len(matches) == 1 and 0 < matches[0].file_size <= 262_144, 'missing, duplicate or oversized dev member')
        with package.open(matches[0], 'r') as source:
            raw = source.read(262_145)
    require(sha256(raw).hexdigest() == registry['raw_sha256'], 'official dev member SHA-256 mismatch')
    return raw


def training_texts(train_path, data):
    source, checksum = _read_source(train_path, fixture=False)
    require(checksum == OFFICIAL_TRAIN_SHA256, 'training source for overlap changed')
    ids = set(data.train.ids.tolist())
    texts = {row.tokens for row in source if row.id in ids}
    require(sum(row.id in ids for row in source) == len(ids), 'overlap training IDs do not identify source rows')
    return texts


def encode_panel(raw: bytes, registry: dict, vocab: dict, max_len: int, texts: set):
    require(sha256(raw).hexdigest() == registry['raw_sha256'], 'dev member digest mismatch before parsing')
    lines = raw.split(b'\n')
    if lines[-1] == b'':
        lines.pop()
    require(bool(lines) and lines[0].removesuffix(b'\r') == b'sentence\tlabel', 'bad dev TSV header')
    require(len(lines) == registry['n'] + 1, 'unexpected dev row count')
    rows, tokens, masks = [], [], []
    class_counts = [0, 0]
    overlap_texts = set()
    token_counts = dict(raw=0, valid=0, unknown=0, truncated=0, truncated_rows=0, empty_rows=0)
    for row_id, line in enumerate(lines[1:], 2):
        parts = line.removesuffix(b'\r').split(b'\t')
        require(len(parts) == 2 and parts[1] in {b'0', b'1'}, f'bad labelled dev TSV line {row_id}')
        label, normalized = int(parts[1]), normalize(parts[0].decode('utf-8'))
        ids, mask = encode_tokens(normalized, vocab, max_len=max_len)
        matched = normalized in texts
        if matched:
            overlap_texts.add(normalized)
        rows.append([row_id, label, matched])
        tokens.append(ids)
        masks.append(mask)
        class_counts[label] += 1
        token_counts['raw'] += len(normalized)
        token_counts['valid'] += sum(mask)
        token_counts['unknown'] += ids.count(1)
        token_counts['truncated'] += max(0, len(normalized) - max_len)
        token_counts['truncated_rows'] += len(normalized) > max_len
        token_counts['empty_rows'] += not normalized
    require(class_counts == registry['class_counts'], 'official dev class counts mismatch')
    x = torch.tensor(tokens, dtype=torch.long, device='cpu')
    mask = torch.tensor(masks, dtype=torch.bool, device='cpu')
    require(torch.equal(mask, x.ne(0)) and bool(mask.any(dim=1).all()), 'bad dev encoding mask')
    panel = {'member_sha256': registry['raw_sha256'], 'rows': rows, 'class_counts': class_counts,
             'overlap_scope': OVERLAP, 'matched_normalized_texts': len(overlap_texts),
             'token_counts': token_counts, 'tokens': _tensor_record(x), 'mask': _tensor_record(mask)}
    return panel, x, mask


def check_rows(rows, panel):
    require(isinstance(rows, list) and len(rows) == len(panel['rows']), 'wrong number of predictions')
    for row, (row_id, label, _) in zip(rows, panel['rows'], strict=True):
        require(isinstance(row, list) and len(row) == 5, 'bad prediction shape')
        i, y, a, b, pred = row
        require(type(i) is int and type(y) is int and i == row_id and y == label
                and type(a) is float and type(b) is float and math.isfinite(a) and math.isfinite(b)
                and math.isfinite(b - a) and type(pred) is int and pred == int(b > a),
                f'bad prediction order, label, logits or prediction at source row {row_id}')


def counts(rows):
    class_counts, class_correct = [0, 0], [0, 0]
    ranked, losses = [], []
    positive = 0
    for _, y, a, b, pred in rows:
        class_counts[y] += 1
        class_correct[y] += pred == y
        positive += pred
        score = b - a
        losses.append(max(0., -score if y else score) + math.log1p(math.exp(-abs(score))))
        ranked.append((score, y))
    ranked.sort(key=lambda pair: pair[0])
    # Twice the Mann–Whitney U: count strict wins twice, score ties once.
    neg_before = twice_u = i = 0
    while i < len(ranked):
        j, pos = i + 1, ranked[i][1]
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            pos += ranked[j][1]
            j += 1
        neg = j - i - pos
        twice_u += pos * (2 * neg_before + neg)
        neg_before += neg
        i = j
    n, correct = len(rows), sum(class_correct)
    both = 2 * class_counts[0] * class_counts[1]
    return {'n': n, 'correct': correct, 'accuracy': correct / n if n else None,
            'nll': math.fsum(losses) / n if n else None, 'auroc': twice_u / both if both else None,
            'class_counts': class_counts, 'class_correct': class_correct, 'positive': positive,
            'class_recall': [c / size if size else None for c, size in zip(class_correct, class_counts, strict=True)],
            'positive_rate': positive / n if n else None}


@torch.inference_mode()
def infer(job, vocab_size, weights, device, panel, x, mask, should_stop):
    with torch.random.fork_rng(devices=[]):
        model = job.model(vocab_size)
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    rows, quant, mixing = [], dict.fromkeys(('embed', 'q', 'k', 'deep')), None
    for start in range(0, len(x), job.batch_size):
        if should_stop():
            return None
        end = start + job.batch_size
        valid = mask[start:end].to(device)
        logits, _, detail = model(x[start:end].to(device), valid, details=True)
        require(logits.dtype == torch.float32 and logits.shape == (len(valid), 2)
                and bool(logits.isfinite().all()), 'nonfinite or malformed PA2 dev logits')
        for (i, y, _), (a, b) in zip(panel['rows'][start:end], logits.cpu().tolist(), strict=True):
            rows.append([i, y, a, b, int(b > a)])
        attention = detail['attention']
        grouped = {'embed': (detail['embed'], detail['embed_codes'], (1, 2, 3)),
                   'deep': (detail['deep'], detail['deep_codes'], (1, 2, 3)),
                   'q': (attention['q_stats'], attention['q'], (1, 3, 4)),
                   'k': (attention['k_stats'], attention['k'], (1, 3, 4))}
        for site, (stats, code, dims) in grouped.items():
            if stats is not None:
                require(torch.equal(stats['event'], (code != 0).sum(dim=dims))
                        and bool((stats['denominator'] == valid.sum() * code.shape[-1]).all()),
                        f'{site}: dev audit does not agree with actual codes')
            quant[site] = _merge_quantizer(quant[site], stats)
        mixing = _merge_counts(mixing, {k: v for k, v in attention['mixing'].items() if k not in _ROW_ARRAYS})
    check_rows(rows, panel)
    return {'rows': rows, 'counts': counts(rows), 'quantizers': _plain(quant), 'mixing': _plain(mixing)}
