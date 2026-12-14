"""Independent scoring and recomputation for the synthetic PA0 panel only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from polarenc.runner import atomic_json, read_checkpoint, read_json, single_writer

from .analysis import count_predictions, primary_summary
from .fixture_train import FixtureJob, cell_directory, certify_training
from .fixtures import fit_fixture

SCORE_VERSION = 'pa0-synthetic-score-v1'
ORDERED_PANEL_SHA256 = '4a6866fc9b6315b322669eaf13983c4582b8f46a2094a461c0d152762db7ca40'


def _digest(document) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def _pending_path(directory: Path, cell: dict) -> Path:
    return directory / 'evaluation' / 'units' / str(cell['seed']) / f"{cell['arm']}.json"


def _scored_identity(plan: dict, seal: dict, cell: dict) -> dict:
    return {'version': SCORE_VERSION, 'plan_id': plan['plan_id'], 'seal_id': seal['seal_id'],
            'identity': cell['identity'], 'checkpoint_sha256': cell['checkpoint_sha256'],
            'holdout_sha256': plan['holdout_sha256'], 'seed': cell['seed'], 'arm': cell['arm'],
            'best_epoch': cell['best_epoch'], 'last_epoch': cell['last_epoch']}


def _read_unit(path: Path, expected: dict) -> dict:
    unit = read_json(path)
    if not isinstance(unit, dict) or set(unit) != {'binding', 'states', 'score_sha256'}:
        raise ValueError(f'invalid scoring record: {path}')
    body = {'binding': unit['binding'], 'states': unit['states']}
    if body['binding'] != expected or _digest(body) != unit['score_sha256']:
        raise ValueError(f'scoring record failed binding or checksum: {path}')
    states = body['states']
    if not isinstance(states, dict) or set(states) != {'best', 'last'}:
        raise ValueError(f'missing best/last predictions: {path}')
    result = {}
    for state, rows in states.items():
        result[state] = count_predictions(rows)
        if any(row['pred'] not in (0, 1) for row in rows):
            raise ValueError(f'scoring records must contain binary predictions: {path}')
        if _digest([(row['id'], row['label']) for row in rows]) != ORDERED_PANEL_SHA256:
            raise ValueError(f'scoring records do not match ordered panel ids and labels: {path}')
    return result


def _derive_summary(directory: Path, plan: dict, seal: dict) -> dict:
    tables = {'best': {}, 'last': {}}
    for cell in seal['checkpoints']:
        data = _read_unit(_pending_path(directory, cell), _scored_identity(plan, seal, cell))
        for state, counts in data.items():
            by_seed = tables[state].setdefault(str(cell['seed']), {})
            if cell['arm'] in by_seed:
                raise ValueError('duplicated scoring cell')
            by_seed[cell['arm']] = counts
    return {'version': SCORE_VERSION, 'status': 'complete', 'synthetic_only': True,
            'plan_id': plan['plan_id'], 'seal_id': seal['seal_id'], 'n_units': len(seal['checkpoints']),
            'n_model_states': 2 * len(seal['checkpoints']), 'counts': tables,
            'primary': {state: primary_summary(counts) for state, counts in tables.items()}}


@torch.inference_mode()
def _score_cell(directory: Path, cell: dict, device: torch.device, panel, vocab_size: int) -> dict:
    state = read_checkpoint(cell_directory(directory, cell), cell['identity'], complete=True)
    job = FixtureJob(seed=cell['seed'], qk_mode=cell['qk_mode'], mapping=cell['mapping'])
    model = job.model(vocab_size).to(device).eval()
    labels, tokens, mask = panel
    result = {}
    for name, weights in (('best', state['best']['model']), ('last', state['model'])):
        model.load_state_dict(weights)
        predictions = []
        for start in range(0, len(labels), job.batch_size):
            end = start + job.batch_size
            logits, _ = model(tokens[start:end].to(device), mask[start:end].to(device))
            if not torch.isfinite(logits).all().item():
                raise ValueError('nonfinite synthetic holdout logits')
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
        result[name] = [{'id': key, 'label': label, 'pred': pred}
                        for (key, label), pred in zip(labels, predictions, strict=True)]
    return result


def score(directory: Path, device: torch.device, *, approve_plan: str | None, stop=None,
          max_new_cells: int | None = None) -> str:
    """Authorize this synthetic run explicitly, then score only complete training matrices."""
    if not isinstance(approve_plan, str) or len(approve_plan) != 64:
        raise ValueError('synthetic evaluation requires --approve-plan with the frozen plan id')
    if max_new_cells is not None and (type(max_new_cells) is not int or max_new_cells < 1):
        raise ValueError('max_new_cells must be a positive integer')
    directory = Path(directory)
    if not (directory / 'plan.json').is_file():
        raise ValueError('evaluation needs a frozen PA0 directory')
    output = directory / 'evaluation' / 'summary.json'
    with single_writer(directory):
        plan, seal = certify_training(directory, device)
        if approve_plan != plan['plan_id']:
            raise ValueError('approval does not match frozen plan id')
        if output.exists():
            if _derive_summary(directory, plan, seal) != read_json(output):
                raise ValueError('published summary does not match scoring units')
            return 'complete'
        panel = None
        completed = 0
        for cell in seal['checkpoints']:
            unit = _pending_path(directory, cell)
            binding = _scored_identity(plan, seal, cell)
            if unit.exists():
                _read_unit(unit, binding)
                continue
            if ((stop is not None and stop.requested)
                    or (max_new_cells is not None and completed >= max_new_cells)):
                return 'paused'
            if panel is None:
                # In particular, do not import the held-out adapter before the gate.
                from .eval_fixture import load_panel

                fixture = fit_fixture()
                max_len = FixtureJob(seed=cell['seed'], qk_mode=cell['qk_mode'], mapping=cell['mapping']).max_len
                panel = load_panel(plan['holdout_sha256'], vocab=fixture.vocab, max_len=max_len)
                if _digest(panel[0]) != ORDERED_PANEL_SHA256:
                    raise ValueError('synthetic holdout order or labels differ from precommitment')
            body = {'binding': binding, 'states': _score_cell(directory, cell, device, panel, fixture.vocab_size)}
            atomic_json(unit, {**body, 'score_sha256': _digest(body)})
            completed += 1
        atomic_json(output, _derive_summary(directory, plan, seal))
    return 'complete'


def verify_scores(directory: Path, device: torch.device) -> dict:
    """Recompute from sealed per-sample outputs; no panel read and no model inference."""
    directory = Path(directory)
    output = directory / 'evaluation' / 'summary.json'
    if not output.is_file():
        raise ValueError('a completed synthetic evaluation is required')
    with single_writer(directory):
        plan, seal = certify_training(directory, device)
        expected = _derive_summary(directory, plan, seal)
        if read_json(output) != expected:
            raise ValueError('published summary does not match scoring units')
        return expected
