"""Deterministic training; only a fully completed optimizer step is committed."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import platform
import random
import signal
import tempfile
import time
from typing import Callable

import torch
import torch.nn.functional as F

from .model import PolarClassifier

CHECKPOINT_FORMAT = 1


@dataclass(frozen=True)
class Job:
    seed: int
    regularizer: float
    embed: str
    deep: str = 'binary'
    epochs: int = 4
    batch_size: int = 64
    steps: int = 4
    width: int = 128
    max_len: int = 64
    heads: int = 4
    ff_width: int = 256

    def model(self, vocab_size: int) -> PolarClassifier:
        return PolarClassifier(vocab_size, self.embed, self.deep, steps=self.steps, width=self.width,
                               max_len=self.max_len, heads=self.heads, ff_width=self.ff_width)


class Stop:
    """Signals set a flag; they never raise midway through optimizer or atomic save."""

    def __init__(self):
        self.requested = False

    def __call__(self, *_):
        self.requested = True


class DirectoryStop:
    def __init__(self, signal_flag: Stop, directory: Path, *, resume=False):
        self.signal_flag = signal_flag
        self.marker = directory/'pause.request'
        if resume:
            self.marker.unlink(missing_ok=True)

    @property
    def requested(self):
        return self.signal_flag.requested or self.marker.exists()


def request_pause(directory: Path):
    if not (directory/'plan.json').is_file():
        raise ValueError('Choose an existing frozen experiment directory')
    atomic_json(directory/'pause.request', {'requested_at_unix': time.time()})


@contextmanager
def stop_signals():
    flag = Stop()
    signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, 'SIGBREAK'):
        signals.append(signal.SIGBREAK)
    previous = {s: signal.signal(s, flag) for s in signals}
    try:
        yield flag
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


@contextmanager
def single_writer(directory: Path):
    """OS-held lock: a killed process does not leave a stale PID lock."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.writer.lock').open('a+b') as handle:
        if os.fstat(handle.fileno()).st_size == 0:
            handle.write(b'\0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f'An experiment writer already holds {directory}') from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f'An experiment writer already holds {directory}') from exc
        yield
        # Closing the handle releases the lock even on exceptional exit.


def atomic_file(path: Path, writer: Callable):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
        if os.name != 'nt':
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        Path(name).unlink(missing_ok=True)


def atomic_json(path: Path, value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
    atomic_file(path, lambda f: f.write((text + '\n').encode('utf-8')))


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def configure_device(request: str) -> torch.device:
    # Set before this process creates a CUDA context.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    device = torch.device(request)
    if device.type not in ('cuda', 'cpu'):
        raise ValueError('Only deterministic CUDA or CPU runners are supported')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is unavailable')
        device = torch.device('cuda', 0 if device.index is None else device.index)
        torch.cuda.set_device(device)
    return device


def device_record(device: torch.device) -> dict:
    import numpy as np
    record = {'device': str(device), 'torch': str(torch.__version__), 'python': platform.python_version(),
              'numpy': str(np.__version__), 'platform': platform.platform(), 'threads': torch.get_num_threads(),
              'precision': 'fp32', 'deterministic': torch.are_deterministic_algorithms_enabled(),
              'tf32_matmul': torch.backends.cuda.matmul.allow_tf32, 'tf32_cudnn': torch.backends.cudnn.allow_tf32}
    if device.type == 'cuda':
        props = torch.cuda.get_device_properties(device)
        record.update(cuda=torch.version.cuda, gpu=props.name, capability=[props.major, props.minor],
                      memory_bytes=props.total_memory, cudnn=torch.backends.cudnn.version(),
                      cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
    return record


def _batch(split, indexes, device):
    return (split.tokens[indexes].to(device), split.mask[indexes].to(device), split.labels[indexes].to(device))


def order_for_epoch(n: int, seed: int, epoch: int) -> torch.Tensor:
    return torch.randperm(n, generator=torch.Generator(device='cpu').manual_seed(seed * 1_000_003 + epoch))


def _rng(device):
    return {'python': random.getstate(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}


def _restore_rng(state, device):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['cuda'], device)


def _plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: _plain(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _model_snapshot(model):
    return {k: v.detach().to('cpu', copy=True) for k, v in model.state_dict().items()}


def _epoch_accum():
    return dict(samples=0, steps=0, total_loss=0., ce_loss=0., rate_loss=0., grad_norm=0., grad_max=0., clipped=0)


@torch.no_grad()
def validation(model, split, batch_size, device, should_stop=lambda: False):
    model.eval()
    correct = 0
    nll = 0.
    for start in range(0, len(split.labels), batch_size):
        if should_stop():
            return None
        x, valid, y = _batch(split, slice(start, start + batch_size), device)
        logits, _ = model(x, valid)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError('Nonfinite validation logits')
        correct += int((logits.argmax(-1) == y).sum())
        nll += float(F.cross_entropy(logits, y, reduction='sum'))
    return {'correct': correct, 'n': len(split.labels), 'nll': nll / len(split.labels)}


def read_checkpoint(directory: Path, identity: str, *, complete=False):
    record = torch.load(directory / 'resume.pt', map_location='cpu', weights_only=True)
    if record.get('format') != CHECKPOINT_FORMAT or record.get('identity') != identity:
        raise ValueError(f'Checkpoint identity does not match frozen configuration: {directory}')
    if complete and (not record.get('complete') or record.get('best') is None):
        raise ValueError(f'Completed training and best model required: {directory}')
    return record


def train(job: Job, data, directory: Path, identity: str, device: torch.device, *,
          stop=None, max_new_steps=None, deadline=None, checkpoint_every=32, emit=print, on_checkpoint=lambda: None):
    """Run or resume a single frozen cell. A paused call returns without evaluating holdout."""
    stop = stop if stop is not None else Stop()
    should_stop = lambda: stop.requested or (deadline is not None and time.monotonic() >= deadline)
    directory = Path(directory)
    with single_writer(directory):
        if directory.joinpath('resume.pt').exists():
            state = read_checkpoint(directory, identity)
            if state['complete']:
                return 'complete'
        else:
            if should_stop():
                return 'paused'
            state = dict(format=CHECKPOINT_FORMAT, identity=identity, complete=False, epoch=0, next_batch=0,
                         completed_steps=0, active_seconds=0., epoch_seconds=0., peak_alloc_bytes=0,
                         peak_reserved_bytes=0, history=[], best=None, accumulator=_epoch_accum())

        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        last = time.monotonic()
        torch.manual_seed(job.seed)
        random.seed(job.seed)
        model = job.model(data.vocab_size).to(device)
        optimizer = torch.optim.AdamW(model.optimizer_groups(), lr=3e-4, betas=(.9, .999), eps=1e-8,
                                      foreach=False, fused=False)
        if 'model' in state:
            model.load_state_dict(state.pop('model'))
            optimizer.load_state_dict(state.pop('optimizer'))
            _restore_rng(state.pop('rng'), device)
            emit(f'{directory.name}: resume epoch {state["epoch"] + 1}, next batch {state["next_batch"] + 1}', flush=True)
        else:
            state['calibration'] = _plain(model.calibrate(data.calibration.tokens, data.calibration.mask, job.batch_size))
            state['params'] = sum(p.numel() for p in model.parameters() if p.requires_grad)

        def tick():
            nonlocal last
            now = time.monotonic()
            state['active_seconds'] += now - last
            state['epoch_seconds'] += now - last
            last = now
            if device.type == 'cuda':
                state['peak_alloc_bytes'] = max(state['peak_alloc_bytes'], torch.cuda.max_memory_allocated(device))
                state['peak_reserved_bytes'] = max(state['peak_reserved_bytes'], torch.cuda.max_memory_reserved(device))

        def commit():
            tick()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            snapshot = dict(state, model=model.state_dict(), optimizer=optimizer.state_dict(), rng=_rng(device))
            atomic_file(directory / 'resume.pt', lambda f: torch.save(snapshot, f))
            on_checkpoint()

        if not directory.joinpath('resume.pt').exists():
            commit()
        k = 0
        n_train = len(data.train.labels)
        n_batches = math.ceil(n_train / job.batch_size)
        while state['epoch'] < job.epochs:
            epoch = state['epoch']
            permutation = order_for_epoch(n_train, job.seed, epoch)
            model.train()
            for i in range(state['next_batch'], n_batches):
                if should_stop() or (max_new_steps is not None and k >= max_new_steps):
                    commit()
                    return 'paused'
                idx = permutation[i * job.batch_size:(i + 1) * job.batch_size]
                x, valid, y = _batch(data.train, idx, device)
                optimizer.zero_grad(set_to_none=True)
                logits, rate_loss = model(x, valid)
                ce = F.cross_entropy(logits, y)
                total = ce + job.regularizer * rate_loss
                if not bool(torch.isfinite(total)):
                    raise FloatingPointError(f'Nonfinite objective in epoch {epoch + 1}, batch {i + 1}')
                total.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True, foreach=False)
                optimizer.step()
                # Convert metrics before advancing the cursor; discard the uncommitted step on error.
                loss_v, ce_v, rate_v, norm = [float(v) for v in (total.detach(), ce.detach(), rate_loss.detach(), grad)]
                acc = state['accumulator']
                batch_n = len(y)
                acc['samples'] += batch_n
                acc['steps'] += 1
                acc['total_loss'] += loss_v * batch_n
                acc['ce_loss'] += ce_v * batch_n
                acc['rate_loss'] += rate_v * batch_n
                acc['grad_norm'] += norm
                acc['grad_max'] = max(acc['grad_max'], norm)
                acc['clipped'] += int(norm > 1.)
                state['next_batch'] = i + 1
                state['completed_steps'] += 1
                k += 1
                if state['completed_steps'] % checkpoint_every == 0:
                    commit()
            val = validation(model, data.valid, job.batch_size, device, should_stop)
            if val is None:
                commit()
                return 'paused'
            tick()
            if state['best'] is None or val['correct'] > state['best']['correct']:
                state['best'] = dict(val, epoch=epoch + 1, model=_model_snapshot(model))
            acc = state['accumulator']
            state['history'].append(dict(epoch=epoch + 1, elapsed_seconds=state['epoch_seconds'], valid=val,
                                         train_steps=acc['steps'], train_samples=acc['samples'], lr=3e-4,
                                         loss=acc['total_loss'] / acc['samples'], ce=acc['ce_loss'] / acc['samples'],
                                         rate_loss=acc['rate_loss'] / acc['samples'], grad_max=acc['grad_max'],
                                         grad_mean=acc['grad_norm'] / acc['steps'], clipped_steps=acc['clipped']))
            state.update(epoch=epoch + 1, next_batch=0, accumulator=_epoch_accum(), epoch_seconds=0.,
                         complete=(epoch + 1 == job.epochs))
            commit()
            emit(f'{directory.name}: epoch {epoch + 1}/{job.epochs}, validation {val["correct"]}/{val["n"]}', flush=True)
            if should_stop() and not state['complete']:
                return 'paused'
        return 'complete'


def best_model(job: Job, data, checkpoint: dict, device: torch.device):
    model = job.model(data.vocab_size).to(device)
    model.load_state_dict(checkpoint['best']['model'])
    return model.eval()
