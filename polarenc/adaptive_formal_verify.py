"""Read-only PE9 internal completion audit, without data or external panels."""
from argparse import ArgumentParser
import hashlib
from pathlib import Path, PurePosixPath
from statistics import mean

import torch

from .adaptive_probe_model import ADAPTIVE_ARMS, PREFIX_PARAMETER_NAMES, PREFIX_WINDOW_NAME
from .frozen_probe import _sha_file
from .pilot import PROJECT, ROOT, digest_object
from .runner import read_json


def _sha(path):
    if path.resolve() != path:
        raise ValueError('Readback artifacts must not redirect to another run')
    return _sha_file(path)['sha256']


def _frozen_tensor_digest(state):
    return digest_object({name: [list(t.shape), str(t.dtype), hashlib.sha256(t.numpy().tobytes()).hexdigest()]
                          for name, t in state.items()})


def _read(root, source):
    root, source = root.resolve(strict=True), source.resolve(strict=True)
    plan, summary = (read_json(root / f) for f in ('plan.json', 'summary.json'))
    pin = digest_object(plan)
    if (plan['stage'] != 'pe9-adaptive-formal' or summary['status'] != 'internal_training_complete'
            or summary['plan_digest'] != pin or summary['complete_cells'] != 40
            or summary['external_evaluation_performed'] is not False):
        raise ValueError('Expected a complete, formal, internal-only PE9 run')
    for filename, checksum in plan['files'].items():
        relative = PurePosixPath(filename)
        if relative.is_absolute() or '..' in relative.parts or '\\' in filename or ':' in filename:
            raise ValueError('Formal file pin must be workspace-relative')
        if _sha(ROOT / relative.as_posix()) != checksum:
            raise ValueError(f'Formal code fingerprint changed: {filename}')
    names = {f'seed-{seed:02d}/{arm}' for seed in range(10) for arm in ADAPTIVE_ARMS}
    if set(plan['cells']) != names or set(summary['checkpoint_sha256']) != names or set(summary['audit_digest']) != names:
        raise ValueError('Missing formal source-seed/arm cells')
    if read_json(root / 'authorization.json') != plan['authorization']:
        raise ValueError('Formal authorization is not the frozen recorded decision')
    if _sha(source / 'summary.json') != plan['source']['summary_sha256']:
        raise ValueError('PE2/PE3 source summary SHA-256 differs')
    old = read_json(source / 'plan.json')
    if digest_object(old) != plan['source']['plan_digest']:
        raise ValueError('PE2/PE3 source plan differs')

    rows = []
    for seed in range(10):
        prior = plan['source']['cells'][str(seed)]
        if prior['name'] != f'fr20/seed-{seed:02d}/signed-binary':
            raise ValueError('Unexpected PE2 signed-binary source path')
        prior_file = source / prior['name'] / 'resume.pt'
        if _sha(prior_file) != prior['checkpoint_sha256']:
            raise ValueError('Original SB checkpoint differs')
        learned = torch.load(prior_file, map_location='cpu', weights_only=True)['best']['model']
        row = dict(seed=seed, source_correct=prior['best_correct'], arms={})
        for arm in ADAPTIVE_ARMS:
            name = f'seed-{seed:02d}/{arm}'
            path = root / name
            checkpoint, record_audit = path / 'resume.pt', path / 'audit.json'
            checksum = _sha(checkpoint)
            if checksum != summary['checkpoint_sha256'][name]:
                raise ValueError(f'Checkpoint differs: {name}')
            record = torch.load(checkpoint, map_location='cpu', weights_only=True)
            envelope = read_json(record_audit)
            check = envelope['audit']
            ident = digest_object({'plan': pin, 'cell': plan['cells'][name]})
            if (digest_object(check) != envelope['audit_digest'] or envelope['audit_digest'] != summary['audit_digest'][name]
                    or envelope['checkpoint_sha256'] != checksum or envelope['identity'] != ident
                    or record['identity'] != ident or record['complete'] is not True
                    or (record['epoch'], record['next_batch'], record['completed_steps']) != (6, 0, 5688)
                    or [h['train_steps'] for h in record['history']] != [948] * 6):
                raise ValueError(f'Cell budget/identity/audit differs: {name}')
            best_epoch = max(range(6), key=lambda i: record['history'][i]['valid']['correct']) + 1
            final_correct = record['history'][-1]['valid']['correct']
            if (record['best']['epoch'] != best_epoch or check['best']['epoch'] != best_epoch
                    or record['history'][best_epoch - 1]['valid']['correct'] != check['best']['correct']
                    or record['best']['correct'] != check['best']['correct'] or final_correct != check['final']['correct']):
                raise ValueError('Internal best/final counts or earliest-epoch rule differs')
            for stage, state in (('best', record['best']['model']), ('final', record['model'])):
                if (_frozen_tensor_digest(state) != check[stage]['model_sha256']
                        or not torch.equal(state[PREFIX_WINDOW_NAME], learned[PREFIX_WINDOW_NAME])
                        or bool(state['token_embedding.weight'][0].any())
                        or any((not torch.equal(state[k], learned[k])) != arm.startswith('U')
                               for k in PREFIX_PARAMETER_NAMES)):
                    raise ValueError(f'Prefix/optimizer-scope audit failed: {name}/{stage}')
            row['arms'][arm] = dict(best_epoch=best_epoch, best_correct=check['best']['correct'],
                                   final_correct=final_correct, valid_n=check['best']['n'])
        rows.append(row)
    if {item['valid_n'] for row in rows for item in row['arms'].values()} != {6737}:
        raise ValueError('Unexpected validation denominator')
    best_rate = {str(seed): summary['pair_audits'][str(seed)]['best']['passes'] for seed in range(10)}
    return dict(run_digest=pin, official_holdout_read=False, rows=rows,
                internal={arm: dict(best_percent=100 * mean(row['arms'][arm]['best_correct'] / 6737 for row in rows),
                                    final_percent=100 * mean(row['arms'][arm]['final_correct'] / 6737 for row in rows))
                          for arm in ADAPTIVE_ARMS},
                independent_cells_verified=40, selected_exposure_by_seed=best_rate)


def main(argv=None):
    import json
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=PROJECT / 'results/pe-joint-v1')
    args = parser.parse_args(argv)
    out = _read(args.directory, args.source)
    print(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
