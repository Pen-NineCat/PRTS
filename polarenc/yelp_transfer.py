"""Evaluate existing PE5 and end-to-end PE2 models on the frozen Yelp test panel."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from statistics import mean
import time

import torch

from .data import prepare
from .frozen_probe import SOURCE_DIGEST, _assert_prefix, _exact_input_overlap, _resume_score
from .holdout import _read_formal, _verified_checkpoint
from .pilot import PROJECT, cell_config, digest_object, file_hashes, freeze, recorded_environment
from .runner import (DirectoryStop, atomic_json, best_model, configure_device, read_json,
                     request_pause, single_writer, stop_signals)
from .sign_dose import _jobs as dose_job, _plan as dose_manifest
from .yelp_metrics import metrics, paired_contrast
from .yelp_panel import YELP_MEMBER, YELP_SHA256, YELP_SOURCE, load_yelp

STAGE = 'pe6-yelp-transfer'
DOSE_DIGEST = 'e9d3b2c22f9ea89090aa1c5e14268ae7eded9fab17d7eaa67ef67285dab4fc6a'
SMOKE_DIGEST = 'ed47f2b35a7991904204008439c6a1f2ef465cf0ab8adc7129c8876f2aabb62e'
SEEDS = tuple(range(10))
DOSES = ('k0', 'k1', 'k2', 'k4')
E2E = ('MB', 'SB')
ARMS = (*DOSES, *E2E)
PANEL = dict(source=YELP_SOURCE, sha256=YELP_SHA256, bytes=166373201, member=YELP_MEMBER, n=38000, max_len=64)
DELTA = .5
PRIMARY = (('k4', 'k0'), ('SB', 'MB'))
AUXILIARY = (('k1', 'k0'), ('k2', 'k1'), ('k4', 'k2'), ('k2', 'k0'))
FILES = ('PolarEncoder/Docs/Plans/PE6_Yelp跨域评估方案.md',
         *(f'PolarEncoder/polarenc/{m}.py' for m in ('yelp_panel', 'yelp_metrics', 'yelp_transfer', 'frozen_probe_eval')))


@dataclass(frozen=True)
class Cell:
    job: object
    dir: Path
    identity: str
    sha256: str
    best_epoch: int

    def metadata(self):
        return dict(identity=self.identity, checkpoint_sha256=self.sha256, best_epoch=self.best_epoch)


def _verify_budget(record, validation_n):
    history = record['history']
    best = record['best']
    if (record['epoch'], record['next_batch'], record['completed_steps'], len(history)) != (6, 0, 5688, 6):
        raise ValueError('Checkpoint must represent the complete original six-epoch budget')
    selected = max(history, key=lambda x: (x['valid']['correct'], -x['epoch']))
    if (best['epoch'] != selected['epoch'] or best['correct'] != selected['valid']['correct']
            or best['n'] != selected['valid']['n'] or best['n'] != validation_n):
        raise ValueError('Best checkpoint is not the internally selected epoch')
    return best


def _context(args, stopped):
    device = configure_device(args.device)
    data = prepare(args.train, stage='formal')
    environment = recorded_environment(device)
    formal, formal_digest, jobs, hashes, _, gates = _read_formal(args.source)
    if (formal_digest != SOURCE_DIGEST or len(jobs) != 50 or gates.get('pe2') is not True
            or formal['environment'] != environment or formal['data_fingerprint'] != data.fingerprint):
        raise ValueError('Frozen PE2 source, environment and SST-2 data must match')
    original = {(j.seed, j.embed): j for j in jobs if j.embed in ('magnitude', 'signed') and j.deep == 'binary'}
    plan5 = read_json(args.dose / 'plan.json')
    expected = dose_manifest('train', formal, {s: original[s, 'signed'] for s in SEEDS}, hashes, data, environment)
    expected['validated_smoke_digest'] = SMOKE_DIGEST
    summary5 = read_json(args.dose / 'summary.json')
    if (plan5 != expected or digest_object(plan5) != DOSE_DIGEST or summary5.get('plan_digest') != DOSE_DIGEST
            or summary5.get('status') != 'internal_training_complete' or summary5.get('completed_cells') != 40
            or summary5.get('cells', {}).keys() != plan5['cells'].keys()
            or summary5.get('paired_audits', {}).keys() != {str(s) for s in SEEDS}):
        raise ValueError('A complete matching PE5 dose run is required')
    cells = {}
    n_valid = len(data.valid.labels)
    for s in SEEDS:
        if stopped():
            return None
        pair = summary5['paired_audits'][str(s)]
        if any(pair.get(k) is not True for k in ('identical_event_support', 'shared_initial_suffix', 'silent_pad')):
            raise ValueError('PE5 pair audit has not passed')
        sb_state = None
        for embed, label in (('magnitude', 'MB'), ('signed', 'SB')):
            job = original[s, embed]
            cell_name = cell_config(job)
            identity = digest_object({'plan': formal_digest, 'cell': asdict(job)})
            record = _verified_checkpoint(args.source / cell_name, identity, hashes[cell_name])
            best = _verify_budget(record, n_valid)
            cells[s, label] = Cell(job, args.source / cell_name, identity, hashes[cell_name], best['epoch'])
            if label == 'SB':
                sb_state = best['model']
        for k in (0, 1, 2, 4):
            if stopped():
                return None
            name = f'seed-{s:02d}/dose-{k}'
            spec, audit = plan5['cells'][name], summary5['cells'][name]
            identity = digest_object({'plan': DOSE_DIGEST, 'cell': spec})
            sha = audit['checkpoint_sha256']
            record = _verified_checkpoint(args.dose / name, identity, sha)
            best = _verify_budget(record, n_valid)
            if (audit.get('identity') != identity or audit.get('best_epoch') != best['epoch']
                    or audit.get('validation_reproduced') is not True or audit.get('frozen_prefix_unchanged') is not True
                    or best['correct'] != audit['internal_validation']['correct']):
                raise ValueError(f'Sealed dose audit mismatches checkpoint: {name}')
            _assert_prefix(best['model'], sb_state)
            _assert_prefix(record['model'], sb_state)
            reader = dose_job(spec, original[s, 'signed'], sb_state)
            cells[s, f'k{k}'] = Cell(reader, args.dose / name, identity, sha, best['epoch'])
    del record, best
    plan = dict(version=1, stage=STAGE, files={**plan5['files'], **file_hashes(FILES)}, environment=environment,
                sst2_fingerprint=data.fingerprint, dose_plan_digest=DOSE_DIGEST, parent_plan_digest=formal_digest,
                panel=PANEL, primary=[list(x) for x in PRIMARY], auxiliary=[list(x) for x in AUXILIARY],
                practical_boundary_pp=DELTA, stop_granularity='one complete model',
                cells={f'seed-{s:02d}/{a}': cells[s, a].metadata() for s in SEEDS for a in ARMS})
    return device, data, cells, plan


@torch.inference_mode()
def score_margins(model, split, batch_size, device, stopped):
    margins = []
    for start in range(0, len(split.labels), batch_size):
        if stopped():
            return None
        rows = slice(start, start + batch_size)
        logits, _ = model(split.tokens[rows].to(device), split.mask[rows].to(device))
        if logits.shape != (len(split.labels[rows]), 2) or not bool(logits.isfinite().all()):
            raise ValueError('Expected two finite logits for each review')
        host = logits.cpu().double()
        margins.extend((host[:, 1] - host[:, 0]).tolist())
    return None if stopped() else margins


def _decision(ci):
    lo, hi = ci
    if lo > DELTA:
        return 'practical_advantage'
    if hi < -DELTA:
        return 'reverse_advantage'
    if lo > -DELTA and hi < DELTA:
        return 'approximately_equivalent'
    return 'inconclusive'


def _report(rows):
    by_arm = {a: {m: mean(rows[s, a][m] for s in SEEDS) for m in ('accuracy', 'roc_auc', 'nll')}
              for a in ARMS}
    for a, summary in by_arm.items():
        summary['recall'] = {str(y): mean(rows[s, a]['correct_by_label'][str(y)] / 19000 for s in SEEDS)
                             for y in (0, 1)}
        summary['predicted_positive'] = mean(rows[s, a]['predicted_positive'] / rows[s, a]['n'] for s in SEEDS)
    contrasts = {}
    for a, b in (*PRIMARY, *AUXILIARY):
        r = {m: paired_contrast([rows[s, a][m] - rows[s, b][m] for s in SEEDS],
                                scale=100. if m != 'nll' else 1.) for m in ('accuracy', 'roc_auc', 'nll')}
        r.update(role='primary' if (a, b) in PRIMARY else 'auxiliary',
                 accuracy_decision=_decision(r['accuracy']['ci95']))
        contrasts[f'{a}-{b}'] = r
    monotonic = sum(all(rows[s, a]['correct'] < rows[s, b]['correct'] for a, b in zip(DOSES[:-1], DOSES[1:]))
                    for s in SEEDS)
    return dict(means=by_arm, contrasts=contrasts, strictly_increasing_seeds=monotonic,
                mb_not_practically_worse=contrasts['SB-MB']['accuracy']['ci95'][1] < DELTA,
                k2_not_practically_worse=contrasts['k4-k2']['accuracy']['ci95'][1] < DELTA,
                per_seed={str(s): {a: rows[s, a] for a in ARMS} for s in SEEDS})


def _run(args, stop):
    deadline = math.inf if args.minutes is None else time.monotonic() + args.minutes * 60
    stopped = lambda: stop.requested or time.monotonic() >= deadline
    context = _context(args, stopped)
    if context is None or stopped():
        return dict(status='paused_before_panel')
    device, data, cells, plan = context
    root = args.directory
    run_digest = freeze(root / 'plan.json', plan)
    if stopped():
        return dict(status='paused_before_panel', run_digest=run_digest)
    loaded = load_yelp(args.archive, data.vocab, should_stop=stopped)
    if loaded is None:
        return dict(status='paused_preparing_panel', run_digest=run_digest)
    panel, panel_metadata = loaded
    n = len(panel.labels)
    if n != PANEL['n'] or panel.labels.bincount(minlength=2).tolist() != [19000, 19000]:
        raise ValueError('Expected the complete balanced frozen Yelp test panel')
    overlap = _exact_input_overlap(data.train, panel, stopped)
    if overlap is None:
        return dict(status='paused_preparing_panel', run_digest=run_digest)
    panel_metadata['exact_encoded_train_overlap_rows'] = overlap
    panel_digest = freeze(root / 'panel.json', {'ids': panel.ids.tolist(), 'labels': panel.labels.tolist(),
                                              'metadata': panel_metadata, 'run_digest': run_digest})
    labels = panel.labels.numpy()
    rows = {}

    def publish(status):
        report = dict(status=status, completed_cells=len(rows), total_cells=len(cells), run_digest=run_digest,
                      panel_digest=panel_digest, dataset=panel_metadata)
        if status == 'complete':
            report['results'] = _report(rows)
        atomic_json(root / 'summary.json', report)
        return report

    for s in SEEDS:
        for a in ARMS:
            if stopped():
                return publish('paused')
            cell = cells[s, a]
            directory = root / f'seed-{s:02d}' / a
            if directory.resolve() != directory:
                raise ValueError('Cell path must not redirect')
            path = directory / 'margins.json'
            meta = dict(run_digest=run_digest, panel_digest=panel_digest, **cell.metadata(), seed=s, arm=a)
            if path.exists():
                score = _resume_score(path, meta)
                recomputed = metrics(score['margins'], labels)
                if score['metrics'] != recomputed:
                    raise ValueError(f'Saved metrics and margin vectors disagree: {path}')
            else:
                record = _verified_checkpoint(cell.dir, cell.identity, cell.sha256)
                model = best_model(cell.job, data, record, device)
                margins = score_margins(model, panel, cell.job.batch_size, device, stopped)
                del model, record
                if margins is None:
                    return publish('paused')
                score = dict(margins=margins, metrics=metrics(margins, labels))
                atomic_json(path, dict(metadata=meta, score=score, record_digest=digest_object(score)))
                print(f'seed-{s:02d}/{a}: committed {n} margins', flush=True)
            rows[s, a] = score['metrics']
            publish('running')
    return publish('complete')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('evaluate', 'pause'):
        p = sub.add_parser(name)
        p.add_argument('--directory', type=Path, default=PROJECT / 'results/pe6-yelp-v2')
        if name == 'pause':
            continue
        p.add_argument('--source', type=Path, default=PROJECT / 'results/pe-joint-v1')
        p.add_argument('--dose', type=Path, default=PROJECT / 'results/pe5-dose-train-v1')
        p.add_argument('--train', type=Path, default=PROJECT / 'data/SST-2/train.tsv')
        p.add_argument('--archive', type=Path, default=PROJECT / 'data/yelp_review_polarity_csv.tgz')
        p.add_argument('--device', default='cuda')
        p.add_argument('--minutes', type=float)
        p.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    args.directory = args.directory.resolve(strict=args.command == 'pause')
    target_plan = args.directory / 'plan.json'
    if target_plan.exists() and read_json(target_plan).get('stage') != STAGE:
        parser.error('Choose a PE6 directory, not another frozen stage')
    if args.command == 'pause':
        if not target_plan.is_file():
            parser.error('Pause requires a frozen PE6 directory')
        request_pause(args.directory)
        return
    for label in ('source', 'dose'):
        path = getattr(args, label).resolve(strict=True)
        if path.is_relative_to(args.directory) or args.directory.is_relative_to(path):
            parser.error('Output must be separate from all frozen model directories')
        setattr(args, label, path)
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error('--minutes must be positive and finite')
    with stop_signals() as signal, single_writer(args.directory):
        stop = DirectoryStop(signal, args.directory, resume=args.resume)
        result = _run(args, stop)
    print(json.dumps({k: v for k, v in result.items() if k not in ('results', 'dataset')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
