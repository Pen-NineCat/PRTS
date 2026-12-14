"""Replay original MB/SB on SST-2 dev and compare operating points with saved Yelp scores."""
from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

from .data import prepare
from .frozen_probe import SOURCE_DIGEST, _resume_score
from .holdout import (ARM_NAMES, DEV_MEMBER, SEEDS, _encode_dev, _open_dev,
                      _read_formal, _resume_cell, _verified_checkpoint)
from .pilot import SOURCE, SOURCE_SHA256, cell_config, digest_object, file_hashes, freeze, recorded_environment
from .runner import (atomic_file, atomic_json, best_model, configure_device, read_json,
                     single_writer, stop_signals)
from .yelp_metrics import metrics, paired_contrast
from .yelp_threshold_diagnostic import ARMS, FPR, PANEL, RUN, compare, roc_counts, roc_svg
from .yelp_transfer import _verify_budget, score_margins

DEV_SHA = '54a9c12c77e402fc14d6a66a506f24d999f596b0176eb777c972cccc2f9cc4b0'
LABEL_COUNTS = {'0': 428, '1': 444}
DEFAULT = ('accuracy', 'auc', 'positive_rate0', 'tpr0', 'tnr0')
FILES = tuple(f'PolarEncoder/polarenc/{name}.py' for name in
              ('sst2_threshold_diagnostic', 'yelp_threshold_diagnostic', 'yelp_transfer', 'yelp_metrics',
               'frozen_probe', 'holdout', 'runner', 'data'))


def verify_decisions(margins, labels, original):
    values = np.asarray(margins, dtype=np.float64)
    if values.shape != (len(labels),) or not np.isfinite(values).all():
        raise ValueError('Expected one finite margin per aligned SST-2 dev row')
    if (values > 0).tolist() != [x['prediction'] for x in original['samples']]:
        raise ValueError('Replayed decision differs from an original SST-2 dev prediction')
    return values


def model_row(margins, labels):
    score = metrics(margins, labels)
    fp, tp = roc_counts(margins, labels == 1)
    tn, hit = (score['correct_by_label'][str(y)] for y in (0, 1))
    n_neg, n_pos = int(fp[-1]), int(tp[-1])
    fpr0 = (n_neg - tn) / n_neg
    row = dict(accuracy=score['accuracy'], auc=score['roc_auc'],
               tpr0=hit / n_pos, tnr0=tn / n_neg, fpr0=fpr0,
               positive_rate0=score['predicted_positive'] / len(labels), fp0=n_neg - tn, tp0=hit)
    return row, (fp / n_neg, tp / n_pos)


def compare_domains(sst2, yelp):
    """Summarize ten same-seed arm contrasts and their Yelp-minus-SST-2 differences."""
    if any([row['seed'] for row in domain] != list(SEEDS) for domain in (sst2, yelp)):
        raise ValueError('Both domains require the same ten seeds in seed order')

    def entry(get):
        def gap(domain):
            return np.asarray([get(row['SB']) - get(row['MB']) for row in domain])

        a, b = gap(sst2), gap(yelp)
        return dict(sst2={**{arm: mean(get(row[arm]) for row in sst2) for arm in ARMS},
                          'SB_minus_MB_pp': paired_contrast(a, scale=100)},
                    yelp={**{arm: mean(get(row[arm]) for row in yelp) for arm in ARMS},
                          'SB_minus_MB_pp': paired_contrast(b, scale=100)},
                    yelp_minus_sst2_gap_pp=paired_contrast(b - a, scale=100))

    return dict(default_and_auc={m: entry(lambda arm: arm[m]) for m in DEFAULT},
                tpr_at_matched_fpr=[entry(lambda arm: arm['tpr_at_fpr'][i]) for i in range(len(FPR))],
                tpr_at_own_domain_default_fpr=[entry(lambda arm: arm['tpr_at_default_fpr'][at])
                                               for at in ARMS])


def _replay(args, stop):
    source, output = args.source, args.output
    plan, parent, jobs, hashes, audits_pass, audits = _read_formal(source)
    if parent != SOURCE_DIGEST or len(jobs) != 50 or audits['pe2'] is not True:
        raise ValueError('Expected the original audited PE2 matrix')
    yelp, _ = compare(args.yelp)
    yelp_plan = read_json(args.yelp / 'plan.json')
    if digest_object(yelp_plan) != RUN or yelp_plan['parent_plan_digest'] != parent:
        raise ValueError('Yelp and SST-2 do not share the frozen PE2 plan')
    spec = dict(version=1, plan_digest=parent, checkpoint_sha256=hashes, archive_sha256=SOURCE_SHA256,
                archive_source=SOURCE, member=DEV_MEMBER, audits_pass=audits_pass, audit_pass_by_family=audits)
    old = source / 'holdout'
    old_run, old_summary = read_json(old / 'run.json'), read_json(old / 'summary.json')
    old_digest = digest_object(spec)
    if (old_run != spec or old_summary['run_digest'] != old_digest or old_summary['plan_digest'] != parent
            or old_summary['status'] != 'complete' or old_summary['complete_cells'] != 50
            or old_summary['dev_sha256'] != DEV_SHA or old_summary['dev_label_counts'] != LABEL_COUNTS):
        raise ValueError('Expected the completed original evaluation on this exact SST-2 dev panel')
    device = configure_device(args.device)
    environment = recorded_environment(device)
    if plan['environment'] != environment or yelp_plan['environment'] != environment:
        raise ValueError('Replay requires the original deterministic evaluation environment')
    data = prepare(args.train, stage='formal')
    if plan['data_fingerprint'] != data.fingerprint or yelp_plan['sst2_fingerprint'] != data.fingerprint:
        raise ValueError('Prepared SST-2 vocabulary/data has changed')

    selected = {}
    for job in jobs:
        arm = ARM_NAMES[job.embed, job.deep]
        if arm not in ARMS:
            continue
        if stop.requested:
            return 'paused_before_dev'
        name = cell_config(job)
        identity = digest_object({'plan': parent, 'cell': asdict(job)})
        cell = yelp_plan['cells'][f'seed-{job.seed:02d}/{arm}']
        checkpoint = _verified_checkpoint(source / name, identity, hashes[name])
        best = _verify_budget(checkpoint, len(data.valid.labels))
        if cell != dict(identity=identity, checkpoint_sha256=hashes[name], best_epoch=best['epoch']):
            raise ValueError('The SST-2 and Yelp best checkpoints must be identical')
        del best, checkpoint
        selected[job.seed, arm] = (job, name, cell)
    if stop.requested:
        return 'paused_before_dev'
    raw = _open_dev(args.archive)  # Opens only the official dev member; never opens test.
    if sha256(raw).hexdigest() != DEV_SHA:
        raise ValueError('SST-2 dev bytes differ from the original PE2 evaluation')
    split, _ = _encode_dev(raw, data.vocab, jobs[0].max_len, ())
    ids, labels = split.ids.tolist(), split.labels.tolist()
    if len(ids) != 872 or {str(y): labels.count(y) for y in (0, 1)} != LABEL_COUNTS:
        raise ValueError('SST-2 dev must be the complete original panel')
    plan_digest = freeze(output / 'plan.json', dict(stage='posthoc-sst2-yelp-threshold', version=1,
                         formal_digest=parent, old_holdout_digest=old_digest, dev_sha256=DEV_SHA,
                         yelp_run_digest=RUN, yelp_panel_digest=PANEL, environment=environment,
                         files=file_hashes(FILES), fpr=list(FPR),
                         cells={name: cell for _, name, cell in selected.values()}))
    panel_digest = freeze(output / 'panel.json', dict(plan_digest=plan_digest, ids=ids, labels=labels))
    label_array = split.labels.numpy()
    rows, curves = [], []
    for seed in SEEDS:
        pair, pair_roc = {}, {}
        for arm in ARMS:
            if stop.requested:
                return 'paused'
            job, name, cell = selected[seed, arm]
            old_metadata = dict(run_digest=old_digest, dev_sha256=DEV_SHA, identity=cell['identity'],
                                checkpoint_sha256=cell['checkpoint_sha256'], job=asdict(job))
            original = _resume_cell(old / name / 'predictions.json', old_metadata, ids, labels)
            meta = dict(plan_digest=plan_digest, panel_digest=panel_digest, seed=seed, arm=arm, **cell)
            path = output / f'seed-{seed:02d}-{arm}.json'
            resumed = path.exists()
            if resumed:
                score = _resume_score(path, meta)
            else:
                checkpoint = _verified_checkpoint(source / name, cell['identity'], cell['checkpoint_sha256'])
                model = best_model(job, data, checkpoint, device)
                del checkpoint
                margins = score_margins(model, split, job.batch_size, device, lambda: stop.requested)
                del model
                if margins is None:
                    return 'paused'
                score = dict(margins=margins)
            values = verify_decisions(score['margins'], labels, original)
            pair[arm], pair_roc[arm] = model_row(values, label_array)
            if not resumed:
                atomic_json(path, dict(metadata=meta, score=score, record_digest=digest_object(score)))
            print(f'Seed {seed:02d} {arm}: all {len(ids)} decisions match original' + (' (resumed)' if resumed else ''),
                  flush=True)
        anchors = (*FPR, *(pair[a]['fpr0'] for a in ARMS))
        for arm in ARMS:
            tpr = np.interp(anchors, *pair_roc[arm]).tolist()
            pair[arm].update(tpr_at_fpr=tpr[:len(FPR)], tpr_at_default_fpr=dict(zip(ARMS, tpr[len(FPR):])))
        rows.append(dict(seed=seed, **pair))
        curves.append(pair_roc)
    report = dict(status='complete', plan_digest=plan_digest, panel_digest=panel_digest,
                  sst2_n=len(ids), yelp_n=38000, models=len(selected), decisions_verified=len(ids) * len(selected),
                  matched_fpr=list(FPR), sst2_rows=rows, yelp_rows=yelp['rows'], **compare_domains(rows, yelp['rows']))
    atomic_file(output / 'sst2-roc.svg', lambda f: f.write(roc_svg(rows, curves, sst2=True).encode('utf-8')))
    atomic_json(output / 'summary.json', report)
    return 'complete'


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('results/pe-joint-v1'))
    parser.add_argument('--yelp', type=Path, default=Path('results/pe6-yelp-v2'))
    parser.add_argument('--output', type=Path, default=Path('results/pe6d-sst2-v1'))
    parser.add_argument('--train', type=Path, default=Path('data/SST-2/train.tsv'))
    parser.add_argument('--archive', type=Path, default=Path('data/SST-2.zip'))
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    args.source, args.yelp, args.output = [p.resolve() for p in (args.source, args.yelp, args.output)]
    if any(args.output == p or p in args.output.parents or args.output in p.parents for p in (args.source, args.yelp)):
        parser.error('output must be separate from the original frozen runs')
    with single_writer(args.output), stop_signals() as stop:
        print(f'SST-2 diagnostic: {_replay(args, stop)}', flush=True)


if __name__ == '__main__':
    main()
