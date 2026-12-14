"""B3-M: train-only calibration, one gated validation pilot, and isolated official test."""

import argparse
from dataclasses import asdict, replace
import math
import os
from pathlib import Path
import statistics
import time

from .shd import (_bind, _output_lock, _positive_int, _read_json, _run_dir,
                  _session_arguments, _write_json)
from .shd_b3_freeze import (B1, B2_MAGNITUDE, B2_REPLAY, CAL_SEEDS, FREEZE, ROOT,
                            SEEDS, _environment, require_disjoint, sha256, verify_freeze)
from .shd_magnitude import _correct, _plan as _b1_plan
from .shd_power import StopController

VARIANT = 'magnitude_calibrated'
OUT = Path('results/shd-b3/magnitude')
VAL_N = 1225
TRAIN_N = 6931
TEST_N = 2264
T95_DF9 = 2.2621571628540993


def _recipe(freeze_sha, provenance, b1):
    from .shd_train import RunConfig

    inherited, old = _b1_plan(b1)
    if any(config != RunConfig('magnitude', seed, 4)
           for seed, config in zip(SEEDS, inherited)):
        raise ValueError('the B1 training recipe is not the registered B3 recipe')
    if any(_read_json(b1 / name)['selected_gain'] != 4
           for name in ('pilot-selection.json', 'pilot-complete.json')):
        raise ValueError('B1 calibration pilots must use gain 4')
    configs = [replace(x, variant=VARIANT) for x in inherited]
    pilot = replace(configs[0], seed=CAL_SEEDS[0])
    recipe = {
        'schema': 1, 'freeze_sha256': freeze_sha,
        'b1_plan_sha256': old['b1_plan_sha256'], 'training_data': old['training_data'],
        'train_cache_sha256': provenance['train_cache']['sha256'],
        'calibration': {'checkpoint_field': 'model', 'variant': 'event',
                        'seeds': list(CAL_SEEDS), 'id_hash_prefix': 'B3-cal-v1:',
                        'sample_count': 1024, 'min_channel_events': 1024,
                        'quantiles': [0.1, 0.9], 'quantile_gate_abs': 0.8,
                        'h_floor': 0.25, 'dtype': 'float32'},
        'exposure': {'signs': [-1, 1], 'min_channel_events': 128, 'min_gate_q90_q10': 0.5,
                     'saturation_gate_abs_ge': 0.95, 'max_saturated_fraction': 0.2,
                     'min_sign_coverage': 0.8, 'exclude_last_step': True},
        'official_test': {'samples': TEST_N, 'attention_pp': 0.5,
                          'main_contrast': 'polarity - magnitude_calibrated',
                          'paired_t_critical_df9': T95_DF9},
        'train_count': TRAIN_N, 'val_count': VAL_N, 'steps': 140,
        'pilot': asdict(pilot), 'formal_seeds': list(SEEDS),
    }
    return configs, pilot, recipe


def _require_json(path, expected):
    if not path.is_file() or _read_json(path) != expected:
        raise ValueError(f'missing or mismatched stage record: {path}')


def _calibration(out, recipe, provenance):
    file = out / 'calibration.json'
    if not file.is_file():
        raise ValueError('run training-side calibration before the pilot')
    seal = {'recipe_sha256': sha256(out / 'recipe.json'), 'sha256': sha256(file)}
    _require_json(out / 'calibration-complete.json', seal)
    values = _read_json(file)
    _check_calibration(values, recipe, provenance)
    return (values['m'], values['h']), seal


def _check_calibration(values, recipe, provenance):
    if values['train_fingerprint'] != recipe['training_data']['train_fingerprint']:
        raise ValueError('calibration was generated from a different train cache')
    expected = {f'pilot/event_gain4_seed{s}/latest.pt':
                provenance['b1']['sha256'][f'pilot/event_gain4_seed{s}/latest.pt'] for s in CAL_SEEDS}
    if ({row['path']: row['sha256'] for row in values['source_checkpoints']} != expected
            or [row['seed'] for row in values['source_checkpoints']] != list(CAL_SEEDS)
            or len(values['m']) != recipe['pilot']['hidden']
            or len(values['h']) != recipe['pilot']['hidden']):
        raise ValueError('calibration source checkpoints or shape do not match the frozen recipe')


def _check_run(out, stage, config, recipe, calibration, binding):
    from .shd_train import _load, _verify_calibrated_state

    location = _run_dir(out, stage, config)
    path = location / 'latest.pt'
    state = _load(path, config)
    meta = recipe['training_data']
    _verify_calibrated_state(state, calibration, binding)
    if (state['status'] != 'complete' or state['epoch'] != config.epochs or state['next_batch'] != 0
            or state['global_step'] != 3300 or state['best_model'] is None
            or state['device'] != meta['device']
            or state['dataset_fingerprint'] != meta['train_fingerprint']):
        raise ValueError(f'incomplete or incompatible run: {location}')
    history = state['history']
    if [row['epoch'] for row in history] != list(range(1, config.epochs + 1)):
        raise ValueError(f'invalid validation history: {location}')
    first_best = max(history, key=lambda row: row['val_accuracy'])
    if (first_best['epoch'], first_best['val_accuracy']) != (state['best_epoch'], state['best_val_accuracy']):
        raise ValueError(f'checkpoint did not select the earliest validation best: {location}')
    return path, state


def _audit_record(out, stage, config, recipe, calibration, binding, *, evaluate=None):
    path, state = _check_run(out, stage, config, recipe, calibration, binding)
    checkpoint_digest = sha256(path)
    file = path.with_name('validation-gate.json')
    identity = {'seed': config.seed, 'best_epoch': state['best_epoch'],
                'checkpoint_sha256': checkpoint_digest, 'plan_sha256': binding}
    if file.is_file():
        payload = _read_json(file)
    elif evaluate is not None:
        result = evaluate(state, config)
        if result is None:
            return None
        payload = {'identity': identity, 'audit': result}
    else:
        raise ValueError(f'missing completed validation audit: {file}')
    audited = payload['audit']
    correct = audited['correct']
    if (payload['identity'] != identity or type(audited['passed']) is not bool
            or audited['train_fingerprint'] != recipe['training_data']['train_fingerprint']
            or type(correct) is not int or audited['count'] != VAL_N or not 0 <= correct <= VAL_N
            or correct / VAL_N != state['best_val_accuracy'] or sha256(path) != checkpoint_digest):
        raise ValueError(f'validation audit does not reproduce the frozen best run: {path.parent.name}')
    if evaluate is not None:
        _bind(file, payload)
    return {**identity, 'audit_sha256': sha256(file), 'val_correct': correct,
            'passed': audited['passed']}



def _train(out, stage, config, calibration, binding, *, cache, device, stop, every):
    from .shd_train import run_training

    location = _run_dir(out, stage, config)
    status = location / 'status.json'
    # Always validate the checkpoint binding, even when a status file says complete.
    if status.is_file() and _read_json(status)['status'] == 'complete':
        return True  # The caller immediately checks latest.pt in _audit_record.
    if stop():
        return False
    print(f'{stage}: {location.name} started/resumed', flush=True)
    start = time.monotonic()
    result = run_training(config, cache=cache, run_dir=location, device=device,
                          should_stop=stop, checkpoint_every=every,
                          gate_calibration=calibration, run_binding=binding)
    _write_json(status, result)
    print(f'{stage}: {location.name} {result["status"]}, epoch {result["epoch"]}, '
          f'{result["global_step"]} updates; invocation {time.monotonic()-start:.1f}s', flush=True)
    return result['status'] == 'complete'


def _formal_ready(out, recipe, calibration, seal, pilot, configs, *, freeze=False):
    pilot_file = out / 'pilot-plan.json'
    _require_json(pilot_file, {'calibration': seal, 'run': asdict(pilot)})
    pilot_row = _audit_record(out, 'pilot', pilot, recipe, calibration, sha256(pilot_file))
    _require_json(out / 'pilot-decision.json', pilot_row)
    if not pilot_row['passed']:
        raise ValueError('pilot failed the pre-set exposure gate; do not train formal seeds')
    path = out / 'formal-plan.json'
    expected = {'calibration': seal, 'pilot_decision_sha256': sha256(out / 'pilot-decision.json'),
                'runs': [asdict(config) for config in configs]}
    if freeze:
        _bind(path, expected)
    else:
        _require_json(path, expected)
    return sha256(path)


def _paired(values):
    if len(values) != len(SEEDS):
        raise ValueError('the registered paired interval requires ten seeds')
    avg = statistics.mean(values)
    half = T95_DF9 * statistics.stdev(values) / math.sqrt(len(values))
    return {'mean': avg, 'ci95': [avg - half, avg + half]}


def _decision(estimate, all_pass):
    if not all_pass:
        return 'exposure_not_established_for_all_seeds'
    avg, (lo, hi) = estimate['mean'], estimate['ci95']
    if avg >= 0.5 and lo > 0:
        return 'polarity_advantage_over_this_control'
    if lo > -0.5 and hi < 0.5:
        return 'difference_within_practical_equivalence_band'
    if avg <= -0.5 and hi < 0:
        return 'calibrated_control_advantage'
    return 'no_practical_advantage_or_equivalence_established'


def _test(out, args, configs, recipe, calibration, binding, device, stop):
    from .shd_data import load_cache
    from .shd_train import evaluate_test

    # Crucially, even an erroneous or missing --cache is not opened before this stage gate.
    records = [_audit_record(out, 'formal', config, recipe, calibration, binding) for config in configs]
    complete = {'plan_sha256': binding, 'records': records, 'all_passed': all(r['passed'] for r in records)}
    _require_json(out / 'formal-complete.json', complete)
    if stop():
        return False
    cache = load_cache(args.cache)
    fingerprint = {'test_fingerprint': cache.fingerprint}
    if (cache.kind != 'test' or len(cache.labels) != TEST_N or (cache.steps, cache.channels) != (140, 700)
            or fingerprint != _read_json(args.b1 / 'test-set.json')
            or fingerprint != _read_json(args.b2_magnitude / 'test-set.json')):
        raise ValueError('use the same official test split and fingerprint as B1/B2')
    b1_summary = _read_json(args.b1 / 'test-summary.json')['per_seed_accuracy_percent']
    b2_summary = _read_json(args.b2_magnitude / 'test-summary.json')
    if b2_summary['test_count'] != TEST_N:
        raise ValueError('B2 test count does not match the official split')
    test_binding = {**fingerprint, 'formal_complete_sha256': sha256(out / 'formal-complete.json'),
                    'cache_sha256': sha256(args.cache)}
    _bind(out / 'test-set.json', test_binding)
    paired = []
    for config, row in zip(configs, records):
        if stop():
            return False
        seed = config.seed
        scores = {}
        for variant in ('polarity', 'event', 'magnitude'):
            root = args.b2_magnitude if variant == 'magnitude' else args.b1
            file = _run_dir(root, 'formal', replace(config, variant=variant)) / 'test.json'
            baseline = _read_json(file)
            scores[variant] = _correct(baseline, TEST_N)
            reference = (b2_summary['per_seed'][str(seed)]['magnitude'] if variant == 'magnitude'
                         else b1_summary[str(seed)][variant])
            if baseline['accuracy'] * 100 != reference:
                raise ValueError(f'B1/B2 test result does not match its summary for {variant}/{seed}')
        if b2_summary['per_seed'][str(seed)]['polarity_correct'] != scores['polarity']:
            raise ValueError(f'B2 and B1 disagree on the original polarity count for seed {seed}')
        file = _run_dir(out, 'formal', config) / 'test.json'
        identity = {'checkpoint_sha256': row['checkpoint_sha256'], **test_binding}
        if file.is_file():
            trial = _read_json(file)
            if trial['identity'] != identity:
                raise ValueError(f'incompatible official test result: {file}')
            result = trial['result']
        else:
            result = evaluate_test(config, cache=cache, run_dir=file.parent, device=device, should_stop=stop)
            if result['status'] == 'paused':
                return False
            _correct(result, TEST_N)
            _bind(file, {'identity': identity, 'result': result})
        scores[VARIANT] = _correct(result, TEST_N)
        paired.append({'seed': seed, 'gate_passed': row['passed'], 'correct': scores,
                       'accuracy_percent': {v: n / TEST_N * 100 for v, n in scores.items()},
                       'polarity_minus_calibrated_pp': (scores['polarity']-scores[VARIANT]) / TEST_N * 100})
        print(f'official test seed {seed}: {scores[VARIANT]}/{TEST_N}', flush=True)
    primary = _paired([entry['polarity_minus_calibrated_pp'] for entry in paired])
    secondary = {v + '_minus_calibrated_mean_pp': statistics.mean(
        (e['correct'][v] - e['correct'][VARIANT]) / TEST_N * 100 for e in paired)
        for v in ('event', 'magnitude')}
    _bind(out / 'test-summary.json', {**test_binding, 'count': TEST_N, 'per_seed': paired,
                                    'primary_polarity_minus_calibrated_pp': primary,
                                    'decision': _decision(primary, complete['all_passed']),
                                    'all_passed': complete['all_passed'], 'secondary': secondary})
    return True


def _command(args, stop):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from .shd_b3_gate import audit, calibrate
    from .shd_data import load_cache
    from .shd_train import _best_model, _device

    out = args.out.resolve()
    require_disjoint(out, args.b1, args.b2_replay, args.b2_magnitude, args.cache, args.freeze,
                     ROOT / 'ptc_lif', ROOT / 'data')
    testing = args.command == 'test'
    options = dict(stage='test' if testing else 'magnitude', cache=None if testing else args.cache,
                   b1=args.b1, b2_replay=args.b2_replay, b2_magnitude=args.b2_magnitude)
    frozen_sha = sha256(args.freeze)
    provenance = verify_freeze(args.freeze, **options)
    configs, pilot, recipe = _recipe(frozen_sha, provenance, args.b1)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; use the original B1 device')
    device = _device(args.device)
    if str(device) != recipe['training_data']['device']:
        raise ValueError('use the original B1 device')
    if provenance['environment'] != _environment():
        raise ValueError('software or device differs from the B3 freeze')
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')

    def run():
        if args.command == 'calibrate':
            _bind(out / 'recipe.json', recipe)
        else:
            _require_json(out / 'recipe.json', recipe)
        if testing:
            calibration, seal = _calibration(out, recipe, provenance)
            binding = _formal_ready(out, recipe, calibration, seal, pilot, configs)
            return _test(out, args, configs, recipe, calibration, binding, device, stop)
        cache = load_cache(args.cache)
        if (cache.kind != 'train' or cache.fingerprint != recipe['training_data']['train_fingerprint']
                or cache.steps != 140 or cache.channels != 700 or len(cache.train_ids) != TRAIN_N
                or len(cache.val_ids) != VAL_N):
            raise ValueError('use the original B1 train/validation cache and original split')
        if args.command == 'calibrate':
            if not (out / 'calibration-complete.json').is_file():
                values = calibrate(args.b1, cache, device, stop)
                if values is None:
                    return False
                _check_calibration(values, recipe, provenance)
                _bind(out / 'calibration.json', values)
                _bind(out / 'calibration-complete.json', {'recipe_sha256': sha256(out / 'recipe.json'),
                      'sha256': sha256(out / 'calibration.json')})
            _, seal = _calibration(out, recipe, provenance)
            print(f'Training-side calibration frozen: {seal["sha256"]}', flush=True)
            return True

        calibration, seal = _calibration(out, recipe, provenance)

        def evaluate(state, config):
            return audit(_best_model(state, device), config, cache, device, stop)

        training = dict(cache=cache, device=device, stop=stop, every=args.checkpoint_every)
        if args.command == 'pilot':
            file = out / 'pilot-plan.json'
            _bind(file, {'calibration': seal, 'run': asdict(pilot)})
            binding = sha256(file)
            if not _train(out, 'pilot', pilot, calibration, binding, **training):
                return False
            row = _audit_record(out, 'pilot', pilot, recipe, calibration, binding, evaluate=evaluate)
            if row is None:
                return False
            _bind(out / 'pilot-decision.json', row)
            print(f'Pilot exposure {"passed" if row["passed"] else "failed: stop before formal training"}.',
                  flush=True)
            return True
        binding = _formal_ready(out, recipe, calibration, seal, pilot, configs, freeze=True)
        records = []
        for config in configs:
            if not _train(out, 'formal', config, calibration, binding, **training):
                return False
            row = _audit_record(out, 'formal', config, recipe, calibration, binding, evaluate=evaluate)
            if row is None:
                return False
            records.append(row)
            print(f'Validation audit seed {config.seed}: {row["val_correct"]}/{VAL_N}; '
                  f'exposure {"pass" if row["passed"] else "FAIL (retain seed)"}', flush=True)
        _bind(out / 'formal-complete.json', {'plan_sha256': binding, 'records': records,
                                            'all_passed': all(r['passed'] for r in records)})
        return True

    with _output_lock(out):
        finished = run()
        if frozen_sha != sha256(args.freeze):
            raise ValueError('B3 freeze manifest changed during this stage')
        verify_freeze(args.freeze, **options)
    return finished


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command, help_text in (
        ('calibrate', 'freeze the magnitude mapping on B1 event pilots and training IDs'),
        ('pilot', 'train and audit seed 100 without opening official test data'),
        ('formal', 'train/audit all ten paired seeds, only after a passing pilot'),
        ('test', 'separately open and evaluate the official cache after formal completion'),
    ):
        sub = commands.add_parser(command, help=help_text)
        _session_arguments(sub)
        sub.set_defaults(out=OUT)
        sub.add_argument('--freeze', type=Path, default=FREEZE)
        sub.add_argument('--b1', type=Path, default=B1)
        sub.add_argument('--b2-replay', type=Path, default=B2_REPLAY)
        sub.add_argument('--b2-magnitude', type=Path, default=B2_MAGNITUDE)
        if command in ('pilot', 'formal'):
            sub.add_argument('--checkpoint-every', type=_positive_int, default=10)
    args = parser.parse_args(argv)
    stop = StopController(args.max_minutes, args.reserve_percent)
    try:
        with stop.signals():
            complete = not stop() and _command(args, stop)
        if not complete:
            print(f'Paused: {stop.reason or "stop requested"}. Repeat to resume.', flush=True)
    except (ValueError, TypeError, OSError, RuntimeError, KeyError, ImportError) as exc:
        parser.exit(1, f'SHD B3 magnitude: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
