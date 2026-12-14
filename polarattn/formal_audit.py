"""PA2 internal audit summary and read-only verification of a training seal."""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import stat

from .fixtures import ARMS
from .pilot_gate import _SITES, _count, _failure_order, _fields, _matrix, _mixing, _quantizers, _require
from .pilot_protocol import canonical, digest, file_sha256

_CELL_KEYS = ('seed', 'qk_mode', 'mapping')
_RAW_KEYS = (*_CELL_KEYS, 'params', 'completed_steps', 'audit')
_BEST_KEYS = ('best_epoch', 'correct', 'n')
_MATRIX = tuple((seed, mode, mapping) for seed in range(10) for mode, mapping in ARMS)


def _cell_key(cell, where):
    _require(isinstance(cell, Mapping) and all(k in cell for k in _CELL_KEYS), where, 'missing cell identity')
    seed, mode, mapping = (cell[k] for k in _CELL_KEYS)
    _require(type(seed) is int and isinstance(mode, str) and isinstance(mapping, str), where, 'invalid cell identity')
    return seed, mode, mapping


def _positive(value, where):
    _require(_count(value, where) > 0, where, 'must be positive')
    return value


def _budget(plan):
    _require(isinstance(plan, Mapping), 'plan', 'expected a mapping')
    planned = plan.get('cells')
    _require(isinstance(planned, list) and tuple(_cell_key(c, 'plan.cells') for c in planned) == _MATRIX,
             'plan.cells', 'expected the ordered PA2 matrix of ten seeds and nine arms')
    recipe, init = plan.get('recipe'), plan.get('initialization')
    _require(isinstance(recipe, Mapping) and isinstance(init, Mapping), 'plan', 'missing recipe or initialization')
    steps, heads, width, epochs = (_positive(recipe.get(k), f'plan.recipe.{k}') for k in ('steps', 'heads', 'width', 'epochs'))
    params = _positive(init.get('discrete_parameters'), 'plan.initialization.discrete_parameters')
    expected_steps = _positive(plan.get('expected_steps'), 'plan.expected_steps')
    valid_n = _positive(plan.get('valid_n'), 'plan.valid_n')
    _require(width % heads == 0, 'plan.recipe', 'heads must divide width')
    _require(epochs == 6 and expected_steps >= epochs, 'plan.recipe', 'expected six formal training epochs')
    _require(params > 2 * steps * heads, 'plan.initialization', 'continuous parameter count must be positive')
    return steps, heads, width, epochs, params, expected_steps, valid_n


def _rate(num, den):
    return num / den if den else None


def _check_rate(failures, gate, location, num, den, *, low=None, high=None):
    if den:
        exact = Fraction(num, den)
        if (low is None or exact >= low) and (high is None or exact <= high):
            return
    failures.append({'gate': gate, **location, 'numerator': num, 'denominator': den, 'rate': _rate(num, den),
                     'min_rate': float(low) if low is not None else None, 'max_rate': float(high) if high is not None else None,
                     'reason': 'out_of_bounds' if den else 'zero_denominator'})


def _endpoint(observation):
    rate, mode, mapping, num, den = observation
    return {'qk_mode': mode, 'mapping': mapping, 'numerator': num, 'denominator': den, 'rate': float(rate)}


def summarize_audits(cells: list, plan: dict) -> dict:
    """Validate the full PA2 matrix and describe exposure (not PA1 learning admission).

    Raw entries are keyed by seed/QK mode/mapping, and summaries follow plan
    order regardless of input order. Exposure failures are descriptive;
    missing records, invalid budgets, and malformed audits raise ValueError.
    """
    steps, heads, width, epochs, params, expected_steps, valid_n = _budget(plan)
    _require(isinstance(cells, list), 'cells', 'expected a list of records')
    indexed = {}
    expected = set(_MATRIX)
    for i, cell in enumerate(cells):
        where = f'cells[{i}]'
        _fields(cell, _RAW_KEYS, where)
        key = _cell_key(cell, where)
        _require(key in expected and key not in indexed, where, f'unexpected or duplicate cell {key!r}')
        indexed[key] = cell
    _require(indexed.keys() == expected, 'cells', f'missing cells {sorted(expected - indexed.keys())}')

    failures, reports, spreads = [], [], []
    observations = {}
    shared_mask = None
    shape = (steps, heads)
    channels = width // heads
    for seed, mode, mapping in _MATRIX:
        key = seed, mode, mapping
        cell = indexed[key]
        identity = dict(zip(_CELL_KEYS, key, strict=True))
        where = f'cell {key!r}'
        expected_params = params - (2 * steps * heads if mode == 'continuous' else 0)
        _require(_count(cell['params'], where) == expected_params, where, f'params must be {expected_params}')
        _require(_count(cell['completed_steps'], where) == expected_steps, where, f'completed_steps must be {expected_steps}')
        audit = _fields(cell['audit'], (*_BEST_KEYS, 'quantizers', 'mixing'), f'{where}.audit')
        _require(_count(audit['n'], where) == valid_n, where, 'audit.n disagrees with the validation split')
        correct = _count(audit['correct'], f'{where}.correct')
        _require(correct <= valid_n, where, 'audit.correct exceeds audit.n')
        epoch = _count(audit['best_epoch'], f'{where}.best_epoch')
        _require(1 <= epoch <= epochs, where, 'best_epoch outside the PA2 budget')
        mixing, mask = _mixing(audit['mixing'], mode, mapping, shape, channels, valid_n, f'{where}.mixing')
        _require(shared_mask is None or shared_mask == mask, where, 'mask counts disagree on the shared validation split')
        shared_mask = mask
        valid_tokens = mask[0]

        quant = _fields(audit['quantizers'], _SITES, f'{where}.quantizers')
        quant_reports = {}
        for site in _SITES:
            qk = site in ('q', 'k')
            path = f'{where}.quantizers.{site}'
            if qk and mode == 'continuous':
                _require(quant[site] is None, path, 'expected null for continuous Q/K')
                quant_reports[site] = None
                continue
            groups = _quantizers(quant[site], mode if qk else 'binary', shape if qk else (steps,),
                                 channels if qk else width, valid_tokens, path)
            quant_reports[site] = _matrix(groups, heads) if qk else groups
            if mode == 'continuous':
                continue
            for i, group in enumerate(groups):
                step, head = divmod(i, heads) if qk else (i, None)
                location = {**identity, 'site': site, 'step': step}
                if qk:
                    location['head'] = head
                num, den = group['event'], group['denominator']
                observations.setdefault((seed, site, step, head), []).append((Fraction(num, den), mode, mapping, num, den))
                _check_rate(failures, 'event_rate', location, num, den, low=Fraction(17, 100), high=Fraction(23, 100))
                if qk and mode in ('signed', 'magnitude'):
                    _check_rate(failures, 'positive_tail', location, group['pos'], den, low=Fraction(1, 200))
                    _check_rate(failures, 'negative_tail', location, group['neg'], den, low=Fraction(1, 200))
                    _check_rate(failures, 'negative_event_share', location, group['neg'], num,
                                low=Fraction(1, 10), high=Fraction(9, 10))

        if mode == 'signed':
            for i, group in enumerate(mixing):
                step, head = divmod(i, heads)
                location = {**identity, 'step': step, 'head': head}
                _check_rate(failures, 'coactive_pairs', location, group['coactive_pairs'], group['legal_pairs'],
                            low=Fraction(1, 20))
                _check_rate(failures, 'opposite_products', location, group['opposite_products'], group['coactive_products'],
                            low=Fraction(1, 10), high=Fraction(9, 10))
                _check_rate(failures, 'negative_scores', location, group['score_neg'], group['legal_pairs'],
                            low=Fraction(1, 100))
                _check_rate(failures, 'long_zero_score_rows', location, group['long_zero_score_rows'], group['long_rows'],
                            high=Fraction(1, 4))

        reports.append({**identity, 'params': expected_params, 'completed_steps': expected_steps,
                        'n': valid_n, 'correct': correct, 'best_epoch': epoch, 'accuracy': correct / valid_n,
                        'quantizers': quant_reports, 'mixing': _matrix(mixing, heads)})

    max_spread = Fraction(3, 100)
    for (seed, site, step, head), values in sorted(observations.items()):
        first, last = min(values), max(values)
        spread = last[0] - first[0]
        row = {'seed': seed, 'site': site, 'step': step, 'min': _endpoint(first), 'max': _endpoint(last),
               'spread': float(spread), 'max_spread': float(max_spread)}
        if head is not None:
            row['head'] = head
        spreads.append(row)
        if spread > max_spread:
            failures.append({'gate': 'rate_spread', **row})

    return {'exposure_passed': not failures, 'failures': sorted(failures, key=_failure_order), 'cells': reports,
            'rate_spreads': spreads}


def _check_path(path, *, directory=False, optional=False):
    """Reject symlinks, junctions and special files before reading an artifact."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        _require(optional, path, 'missing sealed artifact')
        return False
    is_right_type = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    reparse = getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    _require(is_right_type and not reparse, path, 'invalid sealed artifact path')
    return True


def _read_signed(path, key, *, file_hash=None):
    def distinct_keys(pairs):
        result = dict(pairs)
        _require(len(pairs) == len(result), path, 'duplicate JSON key')
        return result

    content = path.read_bytes()
    if file_hash is not None:
        _require(sha256(content).hexdigest() == file_hash, path, 'audit SHA-256 mismatch')
    payload = json.loads(content.decode('utf-8'), object_pairs_hook=distinct_keys)
    _require(isinstance(payload, dict), path, 'expected a JSON object')
    body = {k: v for k, v in payload.items() if k != key}
    _require(payload.get(key) == digest(body), path, f'{key} digest mismatch')
    return body, payload


def _check_certificate(entry, cell, path, epochs):
    _require(isinstance(entry, dict) and _cell_key(entry, path) == _cell_key(cell, path)
             and entry.get('arm') == cell['arm'] and entry.get('identity') == cell['identity'], path,
             'certificate identity or order disagrees with the plan')
    for key in ('checkpoint_sha256', 'audit_sha256', 'validation_history_sha256'):
        if key == 'validation_history_sha256' and key not in entry:
            continue
        value = entry.get(key)
        _require(isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value), path,
                 f'invalid certificate {key}')
    for key in ('peak_alloc_bytes', 'peak_reserved_bytes'):
        if key in entry:
            _count(entry[key], f'{path}.{key}')
    if 'last_epoch' in entry:
        _require(_count(entry['last_epoch'], path) == epochs, path, 'certificate last_epoch disagrees with the plan')


def verify_seal(directory: Path, plan: dict) -> dict:
    """Return the verified PA2 seal without loading data or deserializing models.

    The supplied plan is the expected binding. This checks artifact bytes and
    reconstructs the internal summary; checkpoint semantics are validated by
    the training runner before it issues a certificate.
    """
    from .formal_protocol import validate_plan_identity

    validate_plan_identity(plan)
    _, _, _, epochs, _, _, _ = _budget(plan)
    directory = Path(directory)
    _check_path(directory, directory=True)
    seal_path = directory / 'training_seal.json'
    _check_path(seal_path)
    body, payload = _read_signed(seal_path, 'seal_id')
    _require(body.get('plan_id') == plan['plan_id'], seal_path, 'seal plan_id mismatch')
    entries = body.get('certificates')
    _require(isinstance(entries, list) and len(entries) == len(_MATRIX), seal_path, 'wrong number of certificates')
    result = body.get('result')
    _require(isinstance(result, dict), seal_path, 'missing or malformed seal result')

    cells = directory / 'cells'
    _check_path(cells, directory=True)
    raw = []
    for cell, entry in zip(plan['cells'], entries, strict=True):
        seed_dir = cells / str(cell['seed'])
        path = seed_dir / cell['arm']
        _check_certificate(entry, cell, path, epochs)
        _check_path(seed_dir, directory=True)
        _check_path(path, directory=True)
        certificate = path / 'certificate.json'
        if _check_path(certificate, optional=True):
            issued, _ = _read_signed(certificate, 'sha256')
            _require(canonical(issued) == canonical(entry), certificate, 'certificate differs from the seal entry')
        checkpoint = path / 'resume.pt'
        _check_path(checkpoint)
        checkpoint_hash = file_sha256(checkpoint)
        _require(checkpoint_hash == entry['checkpoint_sha256'], checkpoint, 'checkpoint SHA-256 mismatch')
        audit_path = path / 'audit.json'
        _check_path(audit_path)
        audit_body, _ = _read_signed(audit_path, 'sha256', file_hash=entry['audit_sha256'])
        _fields(audit_body, ('identity', 'checkpoint_sha256', 'audit'), audit_path)
        _require(audit_body['identity'] == cell['identity'] and audit_body['checkpoint_sha256'] == checkpoint_hash,
                 audit_path, 'audit identity or checkpoint binding mismatch')
        audit = audit_body['audit']
        _require(isinstance(audit, dict), audit_path, 'expected an audit object')
        for key in _BEST_KEYS:
            _require(_count(entry.get(key), f'{path}.{key}') == audit.get(key), audit_path,
                     f'certificate {key} disagrees with the audit')
        raw.append({**{key: entry.get(key) for key in _RAW_KEYS if key != 'audit'}, 'audit': audit})

    _require(canonical(result) == canonical(summarize_audits(raw, plan)), seal_path,
             'recomputed audit summary differs from the seal result')
    return payload
