"""Read-only PA1 audit reconstruction from local artifacts; opens no corpus or model."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .fixtures import ARMS, arm_id
from .pilot_gate import evaluate_dose
from .pilot_protocol import DOSES, SEEDS, VERSION, digest, file_sha256


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _json(path):
    payload = json.loads(path.read_text(encoding='utf-8'))
    _require(isinstance(payload, dict), f'expected object: {path}')
    return payload


def _read_signed(path, key):
    payload = _json(path)
    claimed = payload.pop(key, None)
    _require(claimed == digest(payload), f'bad {key} in {path}')
    return payload, claimed


def _plan(directory, timing_directory):
    path = directory / 'plan.json'
    body = _json(path)
    plan_id = body.pop('plan_id', None)
    _require(body['kind'] == VERSION + ':pilot', f'wrong plan type: {path}')
    cells = body['cells']
    expected_keys = [(dose, seed, mode, mapping) for dose in DOSES for seed in SEEDS for mode, mapping in ARMS]
    plain_cells = [{k: v for k, v in cell.items() if k != 'identity'} for cell in cells]
    _require(len(cells) == len(expected_keys) and plan_id == digest({**body, 'cells': plain_cells}), 'invalid plan binding')
    for cell, (dose, seed, mode, mapping), plain in zip(cells, expected_keys, plain_cells, strict=True):
        _require(plain == {'regularizer': dose, 'seed': seed, 'qk_mode': mode,
                           'mapping': mapping, 'arm': arm_id(mode, mapping)}
                 and cell['identity'] == digest({'plan_id': plan_id, **plain}), 'invalid frozen cell identity')
    timing, timing_id = _read_signed(timing_directory / 'timing.json', 'timing_id')
    _require(timing['kind'] == VERSION + ':timing' and timing_id == body['timing_id']
             and timing['runtime'] == body['runtime'] and timing['fit'] == body['fit']
             and timing['pilot_eligible'] is True, 'timing is not the eligible record bound to this pilot')
    # Verify local source/lock bytes but never fetch the training source.
    repo = Path(__file__).resolve().parents[2]
    for key in ('source_sha256', 'environment_sha256'):
        for relative, sha in body['runtime'][key].items():
            local = (repo / relative).resolve()
            _require(local.is_relative_to(repo) and file_sha256(local) == sha, f'frozen runtime changed: {relative}')
    return {**body, 'plan_id': plan_id}


def _dose_cells(directory, plan, dose, bindings):
    raw = []
    cells = [c for c in plan['cells'] if c['regularizer'] == dose]
    _require(len(cells) == len(bindings), 'dose binding list does not cover the exact planned cells')
    for cell, entry in zip(cells, bindings, strict=True):
        root = directory / f'lambda-{DOSES.index(dose) + 1:02d}' / str(cell['seed']) / cell['arm']
        checkpoint_sha = file_sha256(root / 'resume.pt')
        audit_path = root / 'audit.json'
        expected = {k: cell[k] for k in ('seed', 'arm', 'identity')}
        _require(entry == {**expected, 'checkpoint_sha256': checkpoint_sha, 'audit_sha256': file_sha256(audit_path)},
                 f'dose binding changed: {root}')
        audit, _ = _read_signed(audit_path, 'sha256')
        _require(all(audit.get(k) == v for k, v in cell.items())
                 and audit.get('checkpoint_sha256') == checkpoint_sha, f'audit identity changed: {audit_path}')
        raw.append({k: audit[k] for k in ('seed', 'qk_mode', 'mapping', 'params', 'completed_steps', 'audit')})
    return raw


def _bounds(xs):
    values = list(xs)
    return [min(values), max(values)] if values else None


def _summarize(result):
    margins = Counter(r['gate'] for r in result['failures'])
    failures_by_site = Counter(f"{r['gate']}:{r['site']}" for r in result['failures'] if 'site' in r)
    anchors, signed, tails = [], [], []
    events = {site: [] for site in ('embed', 'deep', 'q', 'k')}
    for cell in result['cells']:
        mode, mapping = cell['qk_mode'], cell['mapping']
        if (mode, mapping) in {('binary', 'pow2_l1'), ('continuous', 'softmax')}:
            anchors.append({k: cell[k] for k in ('seed', 'qk_mode', 'mapping', 'correct', 'n', 'best_epoch')})
        quant = cell['quantizers']
        if mode != 'continuous':
            for site in ('embed', 'deep'):
                events[site].extend(r['event_rate'] for r in quant[site])
            for site in ('q', 'k'):
                entries = [r for slot in quant[site] for r in slot]
                events[site].extend(r['event_rate'] for r in entries)
                if mode in {'signed', 'magnitude'}:
                    tails.extend(entries)
        if mode == 'signed':
            signed.extend(head for slot in cell['mixing'] for head in slot)
    rate_fields = ('coactive_pair_rate', 'opposite_product_share', 'negative_score_rate', 'long_zero_score_rate')
    return {'passed': result['passed'], 'n_failures': len(result['failures']), 'failures_by_gate': dict(sorted(margins.items())),
            'failures_by_site': dict(sorted(failures_by_site.items())),
            'anchors': anchors, 'event_rate_range': _bounds(v for values in events.values() for v in values if v is not None),
            'event_rate_ranges_by_site': {k: _bounds(v for v in vals if v is not None) for k, vals in events.items()},
            'max_rate_spread': max((row['spread'] for row in result['rate_spreads']), default=None),
            'dual_tail_ranges': {k: _bounds(r[k] for r in tails if r[k] is not None)
                                 for k in ('pos_rate', 'neg_rate', 'negative_event_share')},
            'signed_exposure_ranges': {k: _bounds(h[k] for h in signed if h[k] is not None) for k in rate_fields}}


def review(directory: Path, timing_directory: Path) -> dict:
    directory, timing_directory = Path(directory), Path(timing_directory)
    plan = _plan(directory, timing_directory)
    status = _json(directory / 'status.json')
    _require(status['plan_id'] == plan['plan_id'] and status['kind'] == plan['kind'], 'invalid pilot status binding')
    completed = status['completed_doses']
    _require(len(completed) <= len(DOSES), 'too many completed doses')
    doses = []
    for index, row in enumerate(completed, 1):
        dose = DOSES[index - 1]
        gate_path = directory / f'lambda-{index:02d}' / 'gate.json'
        _require(row['regularizer'] == dose and row['gate_sha256'] == file_sha256(gate_path), 'dose status changed')
        gate, _ = _read_signed(gate_path, 'sha256')
        _require(gate['plan_id'] == plan['plan_id'] and gate['regularizer'] == dose, 'gate plan/dose binding changed')
        raw = _dose_cells(directory, plan, dose, gate['checkpoint_and_audit'])
        recipe = plan['recipe']
        outcome = evaluate_dose(raw, steps=recipe['steps'], heads=recipe['heads'], width=recipe['width'],
                                discrete_parameters=plan['initialization']['discrete_parameters'],
                                expected_steps=plan['expected_steps'], valid_n=plan['valid_n'],
                                majority_correct=plan['majority_correct'])
        _require(gate['result'] == outcome and row['passed'] is outcome['passed'] and row['cells'] == len(raw)
                 and row['n_failures'] == len(outcome['failures']), 'recomputed dose gate disagrees')
        doses.append({'regularizer': dose, 'cells': len(raw), 'gate_sha256': row['gate_sha256'], **_summarize(outcome)})
    state = status['status']
    first = next((d['regularizer'] for d in doses if d['passed']), None)
    if state == 'selected':
        _require(first is not None and first == doses[-1]['regularizer'] == status['selected_regularizer'], 'wrong first passing dose')
    elif state == 'not_admitted':
        _require(first is None and len(doses) == len(DOSES) and status['selected_regularizer'] is None, 'invalid non-admission')
    elif state in {'budget_exhausted', 'running', 'paused'}:
        _require(status['selected_regularizer'] is None, 'unfinalized pilot cannot select a dose')
    else:
        raise ValueError(f'unexpected PA1 state: {state}')
    return {'plan_id': plan['plan_id'], 'timing_id': plan['timing_id'], 'status': state,
            'selected_regularizer': status['selected_regularizer'], 'active_seconds_at_status': status['active_seconds'],
            'expected_steps_per_cell': plan['expected_steps'], 'majority_correct': plan['majority_correct'],
            'valid_n': plan['valid_n'], 'doses': doses}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--timing-directory', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(review(args.directory, args.timing_directory), ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
