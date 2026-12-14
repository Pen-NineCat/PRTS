"""PA2 training state, budget and per-cell certification. No archive or evaluation I/O."""

from __future__ import annotations

import math
from pathlib import Path
import time

import torch
from polarenc import runner

from .pilot_protocol import digest, file_sha256

CELL_KEYS = ('seed', 'qk_mode', 'mapping', 'arm', 'identity')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_nonnegative(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _int(x, low=0, high=None):
    return type(x) is int and x >= low and (high is None or x <= high)


def binding(directory: Path) -> dict:
    payload = runner.read_json(directory)
    require(isinstance(payload, dict), f'expected object: {directory}')
    checksum = payload.pop('sha256', None)
    require(checksum == digest(payload), f'checksum mismatch: {directory}')
    return payload


def publish(path: Path, payload: dict):
    runner.atomic_json(path, {**payload, 'sha256': digest(payload)})


class ActiveBudget:
    """Cumulative execution cap plus optional bounded session, with hard-stop debt."""

    def __init__(self, directory: Path, plan: dict, *, started: float, wall_started: float,
                 fresh: bool, session_seconds: float | None = None):
        self.path = directory / 'budget.json'
        self.started, self.limit = started, plan['active_budget_seconds']
        self.plan_id = plan['plan_id']
        require(type(fresh) is bool, 'invalid budget initialization mode')
        require(session_seconds is None or finite_nonnegative(session_seconds) and session_seconds > 0,
                'session time limit must be finite and positive')
        if fresh:
            require(not self.path.exists(), 'refusing to reset an existing formal budget')
            used = 0.0
        else:
            require(self.path.is_file(), 'missing formal budget ledger; do not restart the allowance')
            state = binding(self.path)
            require(state.get('plan_id') == self.plan_id and state.get('limit_seconds') == self.limit
                    and finite_nonnegative(state.get('charged_seconds')), 'formal budget binding changed')
            used = state['charged_seconds']
            anchor = state['active_wall_anchor']
            if anchor is not None:
                require(finite_nonnegative(anchor) and anchor <= wall_started,
                        'cannot safely account for elapsed time after hard stop')
                # Conservative: may include powered-off or idle time after an unclean exit.
                used += wall_started - anchor
        self.used_before_session = used
        self.global_deadline = self.started + max(0., self.limit - used)
        self.deadline = min(self.global_deadline, self.started + session_seconds) if session_seconds is not None else self.global_deadline
        self.commit()

    def used(self):
        return self.used_before_session + time.monotonic() - self.started

    def remaining(self):
        return self.deadline - time.monotonic()

    def stop_status(self, *, reserve=0.):
        if self.global_deadline - time.monotonic() <= reserve:
            return 'budget_exhausted'
        return 'paused'

    def commit(self, *, close=False):
        payload = {'plan_id': self.plan_id, 'limit_seconds': self.limit, 'charged_seconds': self.used(),
                   'active_wall_anchor': None if close else time.time()}
        publish(self.path, payload)


def cell_directory(directory: Path, cell: dict) -> Path:
    return directory / 'cells' / str(cell['seed']) / cell['arm']


def _metrics(metrics, n):
    return (isinstance(metrics, dict) and _int(metrics.get('n'), n, n)
            and _int(metrics.get('correct'), 0, n) and finite_nonnegative(metrics.get('nll')))


def _model_ok(saved, template):
    if not isinstance(saved, dict) or saved.keys() != template.keys():
        return False
    return all(isinstance(a, torch.Tensor) and a.shape == template[k].shape and a.dtype == template[k].dtype
               and a.layout == torch.strided and torch.isfinite(a).all().item() for k, a in saved.items())


def validate_record(record: dict, cell: dict, plan: dict, *, job, vocab_size: int, complete: bool):
    """Verify the cursor and earliest-best selection; do not re-infer any samples."""
    epochs, batch = plan['recipe']['epochs'], plan['recipe']['batch_size']
    train_n = plan['fit']['tensors']['train']['ids']['shape'][0]
    valid_n = plan['valid_n']
    batches = (train_n + batch - 1) // batch
    expected_params = plan['initialization']['discrete_parameters']
    if cell['qk_mode'] == 'continuous':
        expected_params -= 2 * plan['recipe']['steps'] * plan['recipe']['heads']
    epoch, cursor = record.get('epoch'), record.get('next_batch')
    require(record.get('format') == runner.CHECKPOINT_FORMAT and record.get('identity') == cell['identity'],
            'wrong checkpoint format or identity')
    require(_int(epoch, 0, epochs) and _int(cursor, 0, batches), 'invalid training cursor')
    require(record.get('complete') is (epoch == epochs) and (not complete or epoch == epochs)
            and (epoch != epochs or cursor == 0) and _int(record.get('completed_steps'), epoch * batches + cursor, epoch * batches + cursor)
            and plan['expected_steps'] == epochs * batches, 'optimizer step ledger is incomplete')
    acc = record.get('accumulator')
    require(isinstance(acc, dict) and _int(acc.get('steps'), cursor, cursor)
            and _int(acc.get('samples'), min(cursor * batch, train_n), min(cursor * batch, train_n)), 'bad uncommitted epoch ledger')
    hist = record.get('history')
    require(isinstance(hist, list) and len(hist) == epoch, 'validation history disagrees with cursor')
    for index, item in enumerate(hist, 1):
        require(isinstance(item, dict) and _int(item.get('epoch'), index, index)
                and _int(item.get('train_steps'), batches, batches) and _int(item.get('train_samples'), train_n, train_n)
                and _metrics(item.get('valid'), valid_n), 'epoch history does not match the fixed matrix')
    require(record.get('params') == expected_params and all(_int(record.get(k)) for k in ('peak_alloc_bytes', 'peak_reserved_bytes'))
            and finite_nonnegative(record.get('active_seconds')) and isinstance(record.get('calibration'), dict),
            'runtime counts or calibration record missing')
    require(isinstance(record.get('optimizer'), dict) and record['optimizer'].keys() == {'state', 'param_groups'}
            and isinstance(record.get('rng'), dict) and record['rng'].keys() == {'python', 'torch', 'cuda'},
            'incomplete resumable state')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        model = job.model(vocab_size)
    template = model.state_dict()
    require(_model_ok(record.get('model'), template), 'bad/nonfinite model state')
    best = record.get('best')
    if not hist:
        require('best' in record and best is None, 'best checkpoint precedes first validation')
    else:
        selected = max(hist, key=lambda item: item['valid']['correct'])  # stable ties: earliest
        require(_metrics(best, valid_n) and _int(best.get('epoch'), selected['epoch'], selected['epoch'])
                and all(best[k] == selected['valid'][k] for k in ('correct', 'n', 'nll'))
                and _model_ok(best.get('model'), template), 'best checkpoint violates earliest-highest selection')
        if epoch == best['epoch'] and cursor == 0:
            require(all(torch.equal(a, best['model'][k]) for k, a in record['model'].items()),
                    'best and last must agree when they describe the same state')


def load_cell(directory: Path, cell: dict, plan: dict, *, job, vocab_size: int, complete: bool):
    record = runner.read_checkpoint(directory, cell['identity'], complete=complete)
    validate_record(record, cell, plan, job=job, vocab_size=vocab_size, complete=complete)
    return record


def _audit_ok(directory: Path, certificate: dict):
    path = directory / 'audit.json'
    require(file_sha256(path) == certificate['audit_sha256'], f'cell audit bytes changed: {path}')
    audit = binding(path)
    require(audit.keys() == {'identity', 'checkpoint_sha256', 'audit'}
            and audit['identity'] == certificate['identity'] and audit['checkpoint_sha256'] == certificate['checkpoint_sha256'],
            f'audit identity changed: {path}')
    counts = audit['audit']
    require((counts['n'], counts['correct'], counts['best_epoch']) == (certificate['n'], certificate['correct'], certificate['best_epoch']),
            f'audit counts disagree with certificate: {path}')
    return counts


def known_certificate(directory: Path, cell: dict):
    """Verify committed per-cell artifacts before reuse; no model deserialization."""
    path = directory / 'certificate.json'
    certificate = binding(path)
    require(all(certificate.get(k) == cell[k] for k in CELL_KEYS) and certificate['checkpoint_sha256'] == file_sha256(directory / 'resume.pt'),
            f'completed cell identity or checkpoint bytes changed: {directory}')
    counts = _audit_ok(directory, certificate)
    return certificate, counts


def certify_cell(directory: Path, cell: dict, record: dict, audit: dict, checkpoint_sha: str):
    path = directory / 'audit.json'
    payload = {'identity': cell['identity'], 'checkpoint_sha256': checkpoint_sha, 'audit': audit}
    if path.exists():
        require(binding(path) == payload, f'refusing to overwrite conflicting audit: {path}')
    else:
        publish(path, payload)
    best = record['best']
    certificate = {**{k: cell[k] for k in CELL_KEYS}, 'checkpoint_sha256': checkpoint_sha,
                   'audit_sha256': file_sha256(path), 'best_epoch': best['epoch'], 'last_epoch': record['epoch'],
                   'correct': best['correct'], 'n': best['n'], 'params': record['params'],
                   'completed_steps': record['completed_steps'], 'peak_alloc_bytes': record['peak_alloc_bytes'],
                   'peak_reserved_bytes': record['peak_reserved_bytes'],
                   'validation_history_sha256': digest([{k: v for k, v in row.items() if k != 'elapsed_seconds'}
                                                        for row in record['history']])}
    _audit_ok(directory, certificate)
    out = directory / 'certificate.json'
    require(not out.exists(), f'refusing to overwrite certificate: {out}')
    publish(out, certificate)
    return certificate, audit


def existing_audit(directory: Path, cell: dict, checkpoint_sha: str):
    path = directory / 'audit.json'
    data = binding(path)
    require(data.keys() == {'identity', 'checkpoint_sha256', 'audit'}
            and data['identity'] == cell['identity'] and data['checkpoint_sha256'] == checkpoint_sha,
            f'unsealed audit belongs to different checkpoint: {path}')
    return data['audit']
