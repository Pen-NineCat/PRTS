"""PE7: frozen original MB/SB checkpoints on Amazon product reviews and TweetEval."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

from .data import prepare
from .frozen_probe import SOURCE_DIGEST, _exact_input_overlap, _resume_score
from .holdout import ARM_NAMES, SEEDS, _read_formal, _verified_checkpoint
from .new_domain_panel import AMAZON, TWEET, load_amazon, load_tweet
from .new_domain_metrics import summarize_domain
from .pilot import PROJECT, cell_config, digest_object, file_hashes, freeze, recorded_environment
from .runner import (DirectoryStop, atomic_json, best_model, configure_device, read_json,
                     request_pause, single_writer, stop_signals)
from .yelp_threshold_diagnostic import ARMS, RUN, FPR
from .yelp_transfer import _verify_budget, score_margins

STAGE = 'pe7-frozen-cross-domain'
DOMAINS = ('amazon', 'tweet')
FILES = ('PolarEncoder/Docs/Plans/PE7_双新域端到端迁移方案.md',
         *(f'PolarEncoder/polarenc/{m}.py' for m in ('new_domain_panel', 'new_domain_transfer', 'new_domain_metrics',
             'yelp_transfer', 'yelp_panel', 'yelp_threshold_diagnostic', 'yelp_metrics',
             'frozen_probe', 'frozen_probe_eval')))


def _context(args, stopped):
    plan, parent, jobs, checksums, _, audits = _read_formal(args.source)
    yelp_plan = read_json(args.yelp_reference / 'plan.json')
    if (parent != SOURCE_DIGEST or len(jobs) != 50 or audits['pe2'] is not True
            or digest_object(yelp_plan) != RUN or yelp_plan['parent_plan_digest'] != parent):
        raise ValueError('Expected the original audited joint PE2 source and PE6 checkpoint reference')
    device = configure_device(args.device)
    environment = recorded_environment(device)
    data = prepare(args.train, stage='formal')
    if (environment != plan['environment'] or environment != yelp_plan['environment']
            or data.fingerprint != plan['data_fingerprint'] or data.fingerprint != yelp_plan['sst2_fingerprint']):
        raise ValueError('Device, environment or vocabulary differ from the frozen PE2/PE6 protocol')
    cells = {}
    for job in jobs:
        if stopped():
            return None
        arm = ARM_NAMES[job.embed, job.deep]
        if arm not in ARMS:
            continue
        name = cell_config(job)
        identity = digest_object({'plan': parent, 'cell': asdict(job)})
        record = _verified_checkpoint(args.source / name, identity, checksums[name])
        best = _verify_budget(record, len(data.valid.labels))
        checkpoint = dict(identity=identity, checkpoint_sha256=checksums[name], best_epoch=best['epoch'])
        if yelp_plan['cells'][f'seed-{job.seed:02d}/{arm}'] != checkpoint:
            raise ValueError('Original PE2 and PE6 must have the same best checkpoints')
        cells[job.seed, arm] = (job, name, checkpoint)
        del record, best
    spec = dict(version=1, stage=STAGE, source_plan_digest=parent, yelp_plan_digest=RUN,
                files={**plan['files'], **file_hashes(FILES)}, environment=environment, data_fingerprint=data.fingerprint,
                panels=dict(amazon=AMAZON, tweet=TWEET), margins='positive minus negative logit, positive iff > 0',
                matched_fpr=list(FPR), primary_descriptive=['SB-MB: positive recall', 'SB-MB: AUROC'],
                cells={f'seed-{seed:02d}/{arm}': cell for (seed, arm), (_, _, cell) in cells.items()})
    return device, data, cells, spec


def _run(args, stop):
    deadline = math.inf if args.minutes is None else time.monotonic() + args.minutes * 60
    stopped = lambda: stop.requested or time.monotonic() >= deadline
    context = _context(args, stopped)
    if context is None or stopped():
        return dict(status='paused_before_panels')
    device, data, cells, spec = context
    root = args.directory
    run_digest = freeze(root / 'plan.json', spec)
    panels = {}
    for domain, path, loader in (('amazon', args.amazon, load_amazon), ('tweet', args.tweet, load_tweet)):
        if stopped():
            return dict(status='paused_preparing_panels', run_digest=run_digest)
        loaded = loader(path, data.vocab, stopped=stopped)
        if loaded is None:
            return dict(status='paused_preparing_panels', run_digest=run_digest)
        split, metadata = loaded
        overlap = _exact_input_overlap(data.train, split, stopped)
        if overlap is None:
            return dict(status='paused_preparing_panels', run_digest=run_digest)
        metadata['exact_encoded_train_overlap_rows'] = overlap
        panel_digest = freeze(root / domain / 'panel.json', dict(ids=split.ids.tolist(), labels=split.labels.tolist(),
                                                                  metadata=metadata, run_digest=run_digest))
        print(f'{domain}: accepted {metadata["n"]} rows; panel {panel_digest}', flush=True)
        panels[domain] = split, metadata, panel_digest
    rows = {domain: {s: {} for s in SEEDS} for domain in DOMAINS}
    progress = {domain: 0 for domain in DOMAINS}

    def publish(status):
        result = dict(status=status, run_digest=run_digest, completed_cells=sum(progress.values()), total_cells=40,
                      by_domain={d: dict(metadata=panels[d][1], panel_digest=panels[d][2], completed_cells=progress[d])
                                 for d in DOMAINS})
        if status == 'complete':
            result['results'] = {d: summarize_domain(panels[d][0].labels.numpy(), rows[d]) for d in DOMAINS}
        atomic_json(root / 'summary.json', result)
        return {k: v for k, v in result.items() if k != 'results'}

    # Iterate both domains for each model; do not inspect result statistics during inference.
    for seed in SEEDS:
        for arm in ARMS:
            if stopped():
                return publish('paused')
            job, name, cell = cells[seed, arm]
            model = None
            for domain, (split, _, panel_digest) in panels.items():
                if stopped():
                    return publish('paused')
                directory = root / domain / f'seed-{seed:02d}' / arm
                path = directory / 'margins.json'
                if path.resolve() != path:
                    raise ValueError('Output path must not redirect to another run')
                metadata = dict(run_digest=run_digest, panel_digest=panel_digest, domain=domain,
                                seed=seed, arm=arm, **cell)
                if path.exists():
                    score = _resume_score(path, metadata)
                else:
                    if model is None:
                        checkpoint = _verified_checkpoint(args.source / name, cell['identity'], cell['checkpoint_sha256'])
                        model = best_model(job, data, checkpoint, device)
                        del checkpoint
                    margins = score_margins(model, split, job.batch_size, device, stopped)
                    if margins is None:
                        return publish('paused')
                    score = dict(margins=margins)
                    atomic_json(path, dict(metadata=metadata, score=score, record_digest=digest_object(score)))
                    print(f'{domain}/seed-{seed:02d}/{arm}: committed {len(margins)} raw margins', flush=True)
                if len(score['margins']) != len(split.ids):
                    raise ValueError(f'Wrong margin count in {path}')
                rows[domain][seed][arm] = score['margins']
                progress[domain] += 1
                publish('running')
            del model
    return publish('complete')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('evaluate', 'pause'):
        p = sub.add_parser(command)
        p.add_argument('--directory', type=Path, default=PROJECT / 'results/pe7-new-domains-v1')
        if command == 'pause':
            continue
        p.add_argument('--source', type=Path, default=PROJECT / 'results/pe-joint-v1')
        p.add_argument('--yelp-reference', type=Path, default=PROJECT / 'results/pe6-yelp-v2')
        p.add_argument('--train', type=Path, default=PROJECT / 'data/SST-2/train.tsv')
        p.add_argument('--amazon', type=Path, default=PROJECT / 'data/pe7/amazon_review_polarity_csv.tgz')
        p.add_argument('--tweet', type=Path, default=PROJECT / 'data/pe7')
        p.add_argument('--device', default='cuda')
        p.add_argument('--minutes', type=float)
        p.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    args.directory = args.directory.resolve(strict=args.command == 'pause')
    plan = args.directory / 'plan.json'
    if plan.exists() and read_json(plan).get('stage') != STAGE:
        parser.error('Choose a PE7 output directory')
    if args.command == 'pause':
        request_pause(args.directory)
        return
    for name in ('source', 'yelp_reference', 'train', 'amazon', 'tweet'):
        path = getattr(args, name).resolve(strict=True)
        if path.is_relative_to(args.directory) or args.directory.is_relative_to(path):
            parser.error('Output must be separate from all frozen inputs')
        setattr(args, name, path)
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error('--minutes must be positive and finite')
    with single_writer(args.directory), stop_signals() as signal:
        result = _run(args, DirectoryStop(signal, args.directory, resume=args.resume))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
