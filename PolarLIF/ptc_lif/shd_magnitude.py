"""Run the SHD magnitude control against a completed, read-only B1 baseline."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

from .shd import (
    _FORMAL_SEEDS, _SCHEMA, _VARIANTS, _bind, _collect, _output_lock,
    _positive_int, _read_json, _run_dir, _session_arguments, _write_json,
)
from .shd_power import StopController


def _plan(b1):
    from .shd_train import RunConfig

    raw = (b1 / 'formal-plan.json').read_bytes()
    b1_configs = [RunConfig(**config) for config in json.loads(raw)]
    keys = {(config.seed, config.variant): config for config in b1_configs}
    expected = {(seed, variant) for seed in _FORMAL_SEEDS for variant in _VARIANTS}
    if keys.keys() != expected or len(b1_configs) != len(expected):
        raise ValueError('B1 must contain all frozen seeds and variants exactly once')
    template = keys[_FORMAL_SEEDS[0], 'polarity']
    if any(config != replace(template, seed=seed, variant=variant)
           for (seed, variant), config in keys.items()):
        raise ValueError('B1 settings are not identical across paired runs')
    complete = _read_json(b1 / 'formal-complete.json')
    if complete != {'runs': len(expected), 'selected_gain': template.gain}:
        raise ValueError('B1 formal training is incomplete or does not match its plan')
    metadata = _read_json(b1 / 'training-data.json')
    if metadata['schema'] != _SCHEMA:
        raise ValueError('unsupported B1 training manifest')
    control = [replace(keys[seed, 'polarity'], variant='magnitude') for seed in _FORMAL_SEEDS]
    plan = {'b1_plan_sha256': hashlib.sha256(raw).hexdigest(), 'training_data': metadata,
            'runs': [asdict(config) for config in control]}
    return control, plan


def _verify_complete(out, configs, plan):
    from .shd_train import _load

    if not (out / 'magnitude-complete.json').is_file():
        raise ValueError('complete all magnitude training before opening the evaluation cache')
    if (_read_json(out / 'magnitude-plan.json') != plan
            or _read_json(out / 'magnitude-complete.json') != {'runs': len(configs)}):
        raise ValueError('magnitude completion records do not match the frozen plan')
    meta = plan['training_data']
    for config in configs:
        location = _run_dir(out, 'formal', config)
        state = _load(location / 'latest.pt', config)
        if (state['status'] != 'complete' or state['epoch'] != config.epochs
                or state['next_batch'] != 0 or state['best_model'] is None
                or state['best_epoch'] not in range(1, config.epochs + 1)
                or state['device'] != meta['device']
                or state['dataset_fingerprint'] != meta['train_fingerprint']):
            raise ValueError(f'incomplete or incompatible magnitude checkpoint: {location}')


def _correct(record, count):
    accuracy = record['accuracy']
    if (record['status'] != 'complete' or type(record['count']) is not int
            or record['count'] != count or not 0 <= accuracy <= 1):
        raise ValueError('test record is incomplete or not from the paired test set')
    correct = round(accuracy * count)
    if accuracy != correct / count:
        raise ValueError('test accuracy does not match an integer correct count')
    return correct


def _test(out, b1, configs, cache, device, stop):
    from .shd_train import evaluate_test

    trial = {'test_fingerprint': cache.fingerprint}
    if trial != _read_json(b1 / 'test-set.json'):
        raise ValueError('test cache fingerprint differs from B1')
    count = len(cache.labels)
    baseline = _read_json(b1 / 'test-summary.json')['per_seed_accuracy_percent']
    _bind(out / 'test-set.json', trial)
    paired = {}
    for config in configs:
        if stop():
            return False
        seed = config.seed
        b1_dir = _run_dir(b1, 'formal', replace(config, variant='polarity'))
        reference = _read_json(b1_dir / 'test.json')
        polarity = _correct(reference, count)
        if reference['accuracy'] * 100 != baseline[str(seed)]['polarity']:
            raise ValueError(f'B1 polarity records disagree for seed {seed}')
        trial_path = _run_dir(out, 'formal', config) / 'test.json'
        if trial_path.exists():
            magnitude = _correct(_read_json(trial_path), count)
        else:
            result = evaluate_test(config, cache=cache, run_dir=trial_path.parent,
                                   device=device, should_stop=stop)
            if result['status'] == 'paused':
                return False
            magnitude = _correct(result, count)
            _write_json(trial_path, result)
        paired[str(seed)] = {'polarity_correct': polarity, 'magnitude_correct': magnitude,
                             'polarity': polarity / count * 100, 'magnitude': magnitude / count * 100,
                             'polarity_minus_magnitude_pp': (polarity - magnitude) / count * 100}
    diffs = [row['polarity_minus_magnitude_pp'] for row in paired.values()]
    mean = statistics.mean(diffs)
    half = 2.2621571628540993 * statistics.stdev(diffs) / math.sqrt(len(diffs))
    _bind(out / 'test-summary.json', {
        'test_count': count, 'per_seed': paired,
        'mean_accuracy_percent': {key: statistics.mean(row[key] for row in paired.values())
                                  for key in ('polarity', 'magnitude')},
        'polarity_minus_magnitude_pp': {'mean': mean, 'ci95': [mean - half, mean + half],
                                        'wins': sum(diff > 0 for diff in diffs),
                                        'ties': diffs.count(0)},
    })
    print('Magnitude test complete; see test-summary.json.', flush=True)
    return True


def _audit(out, configs, cache, device, stop):
    import torch
    from .shd_train import load_best

    records = []
    with torch.no_grad():
        for config in configs:
            if stop():
                return False
            model = load_best(_run_dir(out, 'formal', config), device=device)
            totals = torch.zeros((2, 2), dtype=torch.int64, device=device)
            for offset in range(0, len(cache.val_ids), config.batch_size):
                if stop():
                    return False
                x, _ = cache.batch(cache.val_ids[offset:offset + config.batch_size], device)
                trajectory = model.neuron(model.input(x))
                prev = trajectory.spikes[:-1]
                unsaturated = trajectory.post_reset[:-1].abs() < 1
                for i, sign in enumerate((1, -1)):
                    fired = prev == sign
                    totals[i, 0] += torch.count_nonzero(fired)
                    totals[i, 1] += torch.count_nonzero(fired & unsaturated)
            records.append({'seed': config.seed, 'sign_counts': [
                {'sign': sign, 'events': n, 'unsaturated': k,
                 'fraction_unsaturated': k / n if n else None}
                for sign, (n, k) in zip((1, -1), totals.tolist())]})
    _bind(out / 'validation-gate.json', {'train_fingerprint': cache.fingerprint, 'records': records})
    print('Magnitude validation audit complete; see validation-gate.json.', flush=True)
    return True


def _command(args, stop):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from .shd_data import load_cache
    from .shd_train import _device

    b1, out = args.b1.resolve(), args.out.resolve()
    if b1 == out or b1 in out.parents or out in b1.parents:
        raise ValueError('use a separate, nonoverlapping output directory from B1')
    configs, plan = _plan(b1)
    with _output_lock(out):
        if args.command != 'run':
            _verify_complete(out, configs, plan)
        if stop():
            return False
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA is unavailable; use the original B1 device')
        device = _device(args.device)
        meta = plan['training_data']
        if str(device) != meta['device']:
            raise ValueError('use the original B1 device')
        cache = load_cache(args.cache)
        if (cache.steps, cache.channels) != (140, configs[0].channels):
            raise ValueError('SHD cache dimensions do not match the frozen plan')
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision('highest')
        if args.command == 'test':
            if cache.kind != 'test':
                raise ValueError('a test cache is required for official evaluation')
            return _test(out, b1, configs, cache, device, stop)
        if cache.kind != 'train' or cache.fingerprint != meta['train_fingerprint']:
            raise ValueError('use the same train/validation cache as B1')
        if args.command == 'audit':
            return _audit(out, configs, cache, device, stop)
        _bind(out / 'magnitude-plan.json', plan)
        result = _collect(out, 'formal', configs, cache=cache, device=device, stop=stop,
                          every=args.checkpoint_every)
        if result is None:
            return False
        _bind(out / 'magnitude-complete.json', {'runs': len(result)})
        print('Magnitude training complete; no test data was read.', flush=True)
        return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, help_text in (('run', 'resume the ten paired training runs'),
                            ('audit', 'measure validation-only gate saturation'),
                            ('test', 'evaluate the completed control on the official test split')):
        sub = commands.add_parser(name, help=help_text)
        _session_arguments(sub)
        sub.add_argument('--b1', type=Path, default=Path('results/shd'), help='read-only B1 results')
        sub.set_defaults(out=Path('results/shd-magnitude'))
        if name == 'run':
            sub.add_argument('--checkpoint-every', type=_positive_int, default=10)
    args = parser.parse_args(argv)
    stop = StopController(args.max_minutes, args.reserve_percent)
    try:
        with stop.signals():
            complete = not stop() and _command(args, stop)
        if not complete:
            print(f'Paused: {stop.reason or "stop requested"}. Repeat to resume.', flush=True)
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        parser.exit(1, f'SHD magnitude: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
