"""Frozen, resumable PA0/E0 synthetic training. This module does not score."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from polarenc import runner

from .fixtures import ARMS, HOLDOUT_SHA256, MAX_LEN, SEEDS, arm_id, fit_fixture

_PLAN_VERSION = 1
_PROTOCOL = 'PA0/E0 synthetic classification only'
_SEAL_VERSION = 1
_PLAN = 'plan.json'
_SEAL = 'training_seal.json'
_CHECKPOINT = 'resume.pt'
_CHECKPOINT_EVERY = 1
_REPO = Path(__file__).resolve().parents[2]
_SOURCES = (
    'PolarAttention/polarattn/__init__.py',
    'PolarAttention/polarattn/analysis.py',
    'PolarAttention/polarattn/attention.py',
    'PolarAttention/polarattn/auditing.py',
    'PolarAttention/polarattn/eval_fixture.py',
    'PolarAttention/polarattn/fixture_train.py',
    'PolarAttention/polarattn/fixtures.py',
    'PolarAttention/polarattn/model.py',
    'PolarAttention/polarattn/pa0.py',
    'PolarAttention/polarattn/scoring.py',
    'PolarEncoder/polarenc/__init__.py',
    'PolarEncoder/polarenc/data.py',
    'PolarEncoder/polarenc/model.py',
    'PolarEncoder/polarenc/runner.py',
)
_ENV_FILES = ('.python-version', 'pyproject.toml', 'uv.lock')


@dataclass(frozen=True, slots=True)
class FixtureJob:
    seed: int
    qk_mode: str
    mapping: str
    steps: int = field(default=2, init=False)
    width: int = field(default=16, init=False)
    heads: int = field(default=2, init=False)
    max_len: int = field(default=MAX_LEN, init=False)
    ff_width: int = field(default=32, init=False)
    batch_size: int = field(default=4, init=False)
    epochs: int = field(default=2, init=False)
    regularizer: float = field(default=.20, init=False)

    def model(self, vocab_size: int):
        from .model import PAClassifier

        return PAClassifier(vocab_size, qk_mode=self.qk_mode, mapping=self.mapping,
                            steps=self.steps, width=self.width, heads=self.heads,
                            max_len=self.max_len, ff_width=self.ff_width)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _file_hash(path: Path) -> str:
    _require(path.is_file() and not path.is_symlink(), f'Missing or invalid file: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    def pairs(items):
        result = dict(items)
        _require(len(items) == len(result), f'Duplicate JSON key: {path}')
        return result

    _require(path.is_file() and not path.is_symlink(), f'Missing or invalid file: {path}')
    result = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=pairs)
    _require(isinstance(result, dict), f'Expected a JSON object: {path}')
    return result


def _batches(ids, batch_size):
    return [ids[start:start + batch_size] for start in range(0, len(ids), batch_size)]


def _expected_plan(device: torch.device, data) -> dict:
    job = FixtureJob(SEEDS[0], *ARMS[0])
    splits = {}
    ids = {}
    for name in ('train', 'calibration', 'valid'):
        split = getattr(data, name)
        fields = {key: getattr(split, key) for key in ('ids', 'tokens', 'mask', 'labels')}
        ids[name] = split.ids.tolist()
        splits[name] = {'n': len(ids[name]), **{
            f'{key}_sha256': _digest({'dtype': str(tensor.dtype), 'shape': list(tensor.shape),
                                     'values': tensor.tolist()})
            for key, tensor in fields.items()
        }}
    all_ids = [item for split_ids in ids.values() for item in split_ids]
    _require(len(all_ids) == len(set(all_ids)), 'Fixture split IDs must be unique and disjoint')
    pool_ids = data.metadata['pool_ids']
    _require(sorted(pool_ids) == sorted(ids['train'] + ids['calibration']),
             'Calibration and update IDs must partition the train pool')
    _require(len(ids['train']) == 3 and job.batch_size < len(ids['valid']) <= 2 * job.batch_size,
             'Fixture must exercise the update tail and two validation batches')
    _require(data.metadata['assignments'] == ids, 'Recorded and encoded fixture assignments differ')
    edges = {
        'calibration_ids': ids['calibration'],
        'valid_batches': _batches(ids['valid'], job.batch_size),
        'update_epochs': [
            {'seed': seed, 'epochs': [
                _batches(data.train.ids[runner.order_for_epoch(len(ids['train']), seed, epoch)].tolist(),
                         job.batch_size)
                for epoch in range(job.epochs)
            ]}
            for seed in SEEDS
        ],
    }
    budget = {key: value for key, value in asdict(job).items() if key not in ('seed', 'qk_mode', 'mapping')}
    cells = [{'seed': seed, 'qk_mode': mode, 'mapping': mapping, 'arm': arm_id(mode, mapping)}
             for seed in SEEDS for mode, mapping in ARMS]
    payload = {
        'version': _PLAN_VERSION,
        'protocol': _PROTOCOL,
        'device': runner.device_record(device),
        'seeds': list(SEEDS),
        'arms': [list(arm) for arm in ARMS],
        'budget': {**budget, 'steps_per_cell': job.epochs * len(_batches(ids['train'], job.batch_size)),
                   'checkpoint_every': _CHECKPOINT_EVERY},
        'fixture': {'fingerprint': data.fingerprint, 'metadata': data.metadata,
                    'vocab_size': data.vocab_size, 'vocab_sha256': _digest(data.vocab), 'splits': splits},
        'holdout_sha256': HOLDOUT_SHA256,
        'edges': edges,
        'source_sha256': {name: _file_hash(_REPO / name) for name in _SOURCES},
        'environment_sha256': {name: _file_hash(_REPO / name) for name in _ENV_FILES},
        'cells': cells,
    }
    plan_id = _digest(payload)
    return {**payload, 'plan_id': plan_id, 'cells': [
        {**cell, 'identity': _digest({'plan_id': plan_id, **cell})} for cell in cells
    ]}


def _load_plan(directory: Path, device: torch.device, data) -> dict:
    path = directory / _PLAN
    _safe_path(directory, path, leaf_is_file=True)
    saved = _read_json(path)
    expected = _expected_plan(device, data)
    _require(_canonical(saved) == _canonical(expected),
             'Frozen training plan mismatch (protocol, matrix, device, fixture, edges, source or environment)')
    return saved


def load_plan(directory: Path, device: torch.device) -> dict:
    """Read and recompute all frozen PA0/E0 bindings, without creating files."""
    return _load_plan(Path(directory), device, fit_fixture())


def cell_directory(directory: Path, cell) -> Path:
    _require(type(cell['seed']) is int and cell['seed'] in SEEDS, 'Unexpected fixture seed')
    arm = arm_id(cell['qk_mode'], cell['mapping'])
    _require(arm == cell['arm'], 'Cell arm does not match its mode and mapping')
    return Path(directory) / 'cells' / str(cell['seed']) / arm


def _exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _safe_path(directory: Path, path: Path, *, leaf_is_file=False):
    """Check existing components under the run directory, including Windows junctions."""
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            pass
        else:
            linked = part.is_symlink() or bool(getattr(info, 'st_reparse_tag', 0))
            _require(not linked, f'Linked run path is not allowed: {part}')
            expect_file = leaf_is_file and part == path
            _require(part.is_file() if expect_file else part.is_dir(), f'Invalid run path: {part}')
        if part == directory:
            break


def _int(value, expected):
    return type(value) is int and value == expected


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _valid_metrics(metrics, n):
    return (isinstance(metrics, dict) and _int(metrics.get('n'), n)
            and type(metrics.get('correct')) is int and 0 <= metrics['correct'] <= n
            and _number(metrics.get('nll')) and metrics['nll'] >= 0)


def _valid_model(saved, template):
    if not isinstance(saved, dict) or saved.keys() != template.keys():
        return False
    return all(isinstance(tensor, torch.Tensor) and tensor.shape == template[name].shape
               and tensor.dtype == template[name].dtype and tensor.layout == torch.strided
               and bool(torch.isfinite(tensor).all()) for name, tensor in saved.items())


def _check_record(path, cell, data, *, complete):
    """Check a runner checkpoint against the exact budget and selection rule."""
    def check(condition, reason):
        _require(condition, f'Invalid checkpoint ({reason}): {path}')

    try:
        record = runner.read_checkpoint(path, cell['identity'], complete=complete)
    except Exception as exc:
        raise ValueError(f'Cannot read expected checkpoint: {path}') from exc
    job = FixtureJob(cell['seed'], cell['qk_mode'], cell['mapping'])
    n_train, n_valid = len(data.train.labels), len(data.valid.labels)
    batches = math.ceil(n_train / job.batch_size)
    epoch, cursor = record.get('epoch'), record.get('next_batch')
    check(_int(record.get('format'), runner.CHECKPOINT_FORMAT)
          and type(epoch) is int and 0 <= epoch <= job.epochs
          and type(cursor) is int and 0 <= cursor <= batches, 'format or cursor')
    done = epoch == job.epochs
    check(record.get('complete') is done and (not complete or done)
          and (not done or cursor == 0) and _int(record.get('completed_steps'), epoch * batches + cursor),
          'completed update count or completion flag')
    accumulator = record.get('accumulator')
    check(isinstance(accumulator, dict) and _int(accumulator.get('steps'), cursor)
          and _int(accumulator.get('samples'), min(cursor * job.batch_size, n_train)), 'current epoch ledger')

    history = record.get('history')
    check(isinstance(history, list) and len(history) == epoch, 'validation history length')
    for index, row in enumerate(history, start=1):
        check(isinstance(row, dict) and _int(row.get('epoch'), index)
              and _int(row.get('train_steps'), batches) and _int(row.get('train_samples'), n_train)
              and _valid_metrics(row.get('valid'), n_valid), 'epoch history ledger')

    # A schema-only CPU model (no forward/calibration); do not disturb the caller's RNG.
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        model = job.model(data.vocab_size)
    template = model.state_dict()
    check(_int(record.get('params'), sum(p.numel() for p in model.parameters() if p.requires_grad))
          and isinstance(record.get('calibration'), dict)
          and _valid_model(record.get('model'), template), 'last model')
    rng, optimizer = record.get('rng'), record.get('optimizer')
    check(isinstance(rng, dict) and rng.keys() == {'python', 'torch', 'cuda'}
          and isinstance(optimizer, dict) and optimizer.keys() == {'state', 'param_groups'}
          and isinstance(optimizer['state'], dict) and isinstance(optimizer['param_groups'], list),
          'resumable RNG/optimizer records')
    for state in optimizer['state'].values():
        step = state.get('step') if isinstance(state, dict) else None
        check(isinstance(step, torch.Tensor) and step.shape == () and step.item() == record['completed_steps'],
              'optimizer update count')

    best = record.get('best')
    if history:
        # max returns the first item on ties, matching the runner's strict promotion rule.
        earliest = max(history, key=lambda row: row['valid']['correct'])
        check(_valid_metrics(best, n_valid) and _int(best.get('epoch'), earliest['epoch'])
              and all(best[key] == earliest['valid'][key] for key in ('correct', 'n', 'nll'))
              and _valid_model(best.get('model'), template), 'earliest highest-correct best model')
        if epoch == best['epoch'] and cursor == 0:
            check(all(torch.equal(tensor, best['model'][key]) for key, tensor in record['model'].items()),
                  'best and last weights differ at the same epoch')
    else:
        check('best' in record and best is None, 'best model before validation')
    return record


def _audit_wrapper(path, cell, digest):
    audit = _read_json(path)
    _require(audit.keys() == {'identity', 'checkpoint_sha256', 'stats'}
             and audit['identity'] == cell['identity'] and audit['checkpoint_sha256'] == digest
             and isinstance(audit['stats'], dict), f'Invalid training audit: {path}')
    _canonical(audit)  # also reject nonfinite JSON values
    return audit


def _expected_seal(directory, plan, data, device, *, saved=None):
    # Read and compare all sealed bytes before any checkpoint deserialize or internal audit.
    inputs = []
    entries = None if saved is None else saved.get('checkpoints')
    if saved is not None:
        _require(isinstance(entries, list) and len(entries) == len(plan['cells']), 'Training seal cell count mismatch')
    for index, cell in enumerate(plan['cells']):
        path = cell_directory(directory, cell)
        checkpoint = path / _CHECKPOINT
        audit = path / 'audit.json'
        _safe_path(directory, checkpoint, leaf_is_file=True)
        _safe_path(directory, audit, leaf_is_file=True)
        digest = _file_hash(checkpoint)
        audit_digest = None
        if entries is not None:
            entry = entries[index]
            _require(isinstance(entry, dict) and all(entry.get(k) == v for k, v in cell.items())
                     and entry.get('checkpoint_sha256') == digest,
                     f'Training seal checkpoint SHA-256 or identity mismatch: {path}')
            audit_digest = _file_hash(audit)
            _require(audit_digest == entry.get('audit_sha256'), f'Training seal audit SHA-256 mismatch: {path}')
            _audit_wrapper(audit, cell, digest)
        inputs.append((cell, path, digest, audit_digest))

    records = [_check_record(path, cell, data, complete=True) for cell, path, _, _ in inputs]
    checkpoints = []
    for (cell, path, digest, audit_digest), record in zip(inputs, records, strict=True):
        _require(_file_hash(path / _CHECKPOINT) == digest, f'Checkpoint changed during verification: {path}')
        audit = path / 'audit.json'
        if saved is None:
            from .auditing import audit_best

            job = FixtureJob(cell['seed'], cell['qk_mode'], cell['mapping'])
            stats = audit_best(job, data, record, device)
            _require(isinstance(stats, dict), 'Expected an internal audit summary object')
            expected = {'identity': cell['identity'], 'checkpoint_sha256': digest, 'stats': stats}
            if _exists(audit):
                _require(_canonical(_audit_wrapper(audit, cell, digest)) == _canonical(expected),
                         f'Unsealed training audit does not match deterministic recomputation: {audit}')
            else:
                runner.atomic_json(audit, expected)
            audit_digest = _file_hash(audit)
        else:
            _require(_file_hash(audit) == audit_digest, f'Audit changed during verification: {path}')
        stats = _audit_wrapper(audit, cell, digest)['stats']
        _require(_int(stats.get('best_epoch'), record['best']['epoch'])
                 and _int(stats.get('correct'), record['best']['correct'])
                 and _int(stats.get('n'), record['best']['n']), f'Audit does not match selected validation: {path}')
        checkpoints.append({**cell, 'checkpoint_sha256': digest, 'audit_sha256': audit_digest,
                            'best_epoch': record['best']['epoch'], 'last_epoch': record['epoch']})
    payload = {'version': _SEAL_VERSION, 'plan_id': plan['plan_id'], 'checkpoints': checkpoints}
    return {**payload, 'seal_id': _digest(payload)}


def _certify_seal(directory, plan, data, device):
    saved = _read_json(directory / _SEAL)
    expected = _expected_seal(directory, plan, data, device, saved=saved)
    _require(_canonical(saved) == _canonical(expected), 'Training seal does not match frozen plan and checkpoints')
    return saved


def assert_pa0_directory(directory: Path) -> None:
    """Identify a PA0/E0 plan before requesting cooperative pause (any device)."""
    directory = Path(directory)
    path = directory / _PLAN
    _safe_path(directory, path, leaf_is_file=True)
    plan = _read_json(path)
    _require(_int(plan.get('version'), _PLAN_VERSION) and plan.get('protocol') == _PROTOCOL,
             'Expected an existing PA0/E0 training directory')


def certify_training(directory: Path, device: torch.device) -> tuple[dict, dict]:
    """Read-only full-matrix gate; do not synthesize a missing or stale training seal."""
    directory = Path(directory)
    data = fit_fixture()
    plan = _load_plan(directory, device, data)
    return plan, _certify_seal(directory, plan, data, device)


def run_training(directory: Path, device: torch.device, *, resume=False, stop=None,
                 max_new_steps_per_cell=None) -> str:
    """Create or resume only this synthetic matrix, atomically sealing on completion."""
    _require(max_new_steps_per_cell is None or
             (type(max_new_steps_per_cell) is int and max_new_steps_per_cell >= 0),
             'max_new_steps_per_cell must be a nonnegative integer or None')
    directory = Path(directory)
    _safe_path(directory, directory / '.writer.lock', leaf_is_file=True)
    if resume:
        _require((directory / _PLAN).is_file(), 'Resume requires an existing frozen training plan')
    elif directory.is_dir():
        _require(not any(path.name != '.writer.lock' for path in directory.iterdir()),
                 'Refusing to overwrite an existing run directory')
    with runner.single_writer(directory):
        data = fit_fixture()
        if resume:
            plan = _load_plan(directory, device, data)
        else:
            _require(not any(path.name != '.writer.lock' for path in directory.iterdir()),
                     'Refusing to overwrite an existing run directory')
            plan = _expected_plan(device, data)
            runner.atomic_json(directory / _PLAN, plan)

        if _exists(directory / _SEAL):
            _certify_seal(directory, plan, data, device)
            return 'complete'

        completed = set()
        for cell in plan['cells']:
            path = cell_directory(directory, cell)
            _safe_path(directory, path / '.writer.lock', leaf_is_file=True)
            _safe_path(directory, path / _CHECKPOINT, leaf_is_file=True)
            if (path / _CHECKPOINT).is_file() and _check_record(path, cell, data, complete=False)['complete']:
                completed.add(cell['identity'])

        _safe_path(directory, directory / 'pause.request', leaf_is_file=True)
        stop = runner.DirectoryStop(stop if stop is not None else runner.Stop(), directory, resume=resume)
        for cell in plan['cells']:
            if cell['identity'] in completed:
                continue
            if stop.requested:
                return 'paused'
            job = FixtureJob(cell['seed'], cell['qk_mode'], cell['mapping'])
            status = runner.train(job, data, cell_directory(directory, cell), cell['identity'], device,
                                  stop=stop, max_new_steps=max_new_steps_per_cell,
                                  checkpoint_every=_CHECKPOINT_EVERY)
            if status == 'complete':
                completed.add(cell['identity'])
            else:
                _require(status == 'paused', f'Unexpected runner result: {status!r}')

        if len(completed) != len(plan['cells']):
            return 'paused'
        # Detect changes to purportedly frozen inputs while the matrix was running.
        _load_plan(directory, device, fit_fixture())
        _require(not _exists(directory / _SEAL), 'Refusing to overwrite an existing training seal')
        seal = _expected_seal(directory, plan, data, device)
        _load_plan(directory, device, fit_fixture())
        _require(not _exists(directory / _SEAL), 'Refusing to overwrite an existing training seal')
        runner.atomic_json(directory / _SEAL, seal)
        return 'complete'
