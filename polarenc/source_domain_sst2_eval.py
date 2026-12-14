"""Once-only PE8X evaluation on the historically revealed official SST-2 dev member."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
import torch

from .audit import audit_model, exposure_checks
from .frozen_probe import _exact_input_overlap
from .frozen_probe_eval import _input_diagnostics
from .holdout import _encode_dev, _open_dev, _tsv_rows
from .data import normalize
from .new_domain_metrics import summarize_domain
from .new_domain_review import verify_auc
from .pilot import PROJECT, digest_object, file_hashes, freeze, recorded_environment
from .runner import Job, atomic_json, configure_device, read_json, single_writer, stop_signals
from .source_domain_analysis import CELLS, SEEDS, T_PRIMARY, _interval, analyze_positive_counts
from .source_domain_prepare import load_prepared
from .source_domain_sst2_gate import DESIGN, PREPARED, REVISION, TARGET
from .source_domain_verify import _read_checkpoint, verify_run

RUN = '4a5f5d1b2dc9e64a394929ea20b57b2f67ed62c075902441e5613f6f6a4f1e32'
TRAIN_AUTH = '52bef5f0ed56c87be43712fff0ad8de54c3797d8cfb279a6256cd2ebed5b384f'
STAGES = ('best','final')
DOMAINS = ('sst2','amazon')
ARMS = ('MB','SB')
FILES = (DESIGN, *(f'PolarEncoder/polarenc/{m}.py' for m in ('source_domain_sst2_eval','source_domain_analysis',
          'source_domain_sst2_gate','source_domain_verify','source_domain_prepare','holdout','frozen_probe',
          'frozen_probe_eval','new_domain_metrics','new_domain_review','yelp_metrics','yelp_threshold_diagnostic','audit')))


@torch.inference_mode()
def _score(model, panel, device, stop):
    values=[]
    for i in range(0,len(panel.labels),64):
        if stop.requested:
            return None
        rows=slice(i,i+64)
        logits,_=model(panel.tokens[rows].to(device),panel.mask[rows].to(device))
        if logits.shape!=(len(panel.labels[rows]),2) or not bool(logits.isfinite().all()):
            raise ValueError('Expected finite binary logit pairs for every historical target row')
        logits=logits.cpu().double()
        margin=logits[:,1]-logits[:,0]
        if not torch.equal((margin>0).long(),logits.argmax(1)):
            raise AssertionError('Zero-margin rule does not match argmax')
        values.extend(margin.tolist())
    return values


def summarize(scores, labels, rates, internal, n_positive=444, n_negative=428):
    if (labels.shape!=(n_positive+n_negative,) or set(labels.tolist())!={0,1}
            or int((labels==1).sum())!=n_positive or set(scores)!=set(STAGES) or set(rates)!=set(STAGES)
            or any(set(table)!=set(SEEDS) or any(set(a)!=set(CELLS) for a in table.values())
                   for t in (scores,rates) for table in t.values())):
        raise ValueError('Refuse partial, unbalanced-against-protocol or misaligned evaluation data')
    states={}
    for state in STAGES:
        cellrows={}
        rates_by_seed={}
        domains={}
        wins={}
        for domain in DOMAINS:
            group={seed:{a:scores[state][seed][f'{domain}/{a}'] for a in ARMS} for seed in SEEDS}
            domains[domain]=summarize_domain(labels,group)
            for row in domains[domain]['rows']:
                seed=row['seed']
                audits={arm:rates[state][seed][f'{domain}/{arm}'] for arm in ARMS}
                issues=exposure_checks(audits,baseline='MB',majority_correct=n_positive,check_learning=False)
                rates_by_seed.setdefault(str(seed),{})[domain]=dict(passes=not issues,issues=issues,arms=audits)
                pos=labels==1
                a,b=[np.asarray(group[seed][arm],dtype=np.float64)[pos]>0 for arm in ARMS]
                wins.setdefault(str(seed),{})[domain]={'SB_only':int((b & ~a).sum()), 'MB_only':int((a & ~b).sum())}
                cells=cellrows.setdefault(seed,{})
                for arm in ARMS:
                    m=np.asarray(group[seed][arm],dtype=np.float64)
                    count=row[arm]['counts']
                    if (count['tp']!=int(((m>0)&pos).sum()) or count['tn']!=int(((m<=0)&~pos).sum())
                            or count['correct']!=audits[arm]['correct'] or not np.isclose(audits[arm]['nll'],row[arm]['nll'],rtol=0,atol=1e-6)
                            or not np.isclose(verify_auc(m,labels),row[arm]['roc_auc'],rtol=0,atol=1e-12)):
                        raise ValueError('Margins disagree with independent exact counts, NLL, or average-rank AUROC')
                    cells[f'{domain}/{arm}']=count['tp']
                if int((b & ~a).sum())-int((a & ~b).sum())!=cells[f'{domain}/SB']-cells[f'{domain}/MB']:
                    raise AssertionError('Positive-class paired wins disagree with the net effect')
        all_rates=all(v['passes'] for s in rates_by_seed.values() for v in s.values())
        analysis=analyze_positive_counts(cellrows,n_positive=n_positive,matched_exposure=all_rates and internal['rates'][state],
                                         readable=internal['selected_accuracy_readable'])
        ga=_interval([100*(row['amazon/SB']-row['amazon/MB'])/n_positive
                      for row in cellrows.values()],T_PRIMARY,.95)
        states[state]=dict(interaction=analysis,amazon_gap=ga,domains=domains,exposure=rates_by_seed,
                           positive_discordance_by_seed=wins,external_exposure_passes=all_rates)
    return states


def _run(args, stop):
    plan=read_json(args.training/'plan.json')
    trained=read_json(args.training/'summary.json')
    if digest_object(plan)!=RUN:
        raise ValueError('Use the original completed PE8X plan')
    spec=dict(kind='pe8x-historical-dev-evaluation-v1',scope='exploratory previously revealed target only',
              authority_ref='User authorized the next evaluation: 继续; goal-da5494b9-3c03-4120-a857-dd86d0475a87/revision-1',
              training_plan_digest=RUN,train_approval_digest=TRAIN_AUTH,target=TARGET,prepared_digest=PREPARED,
              epochs_precommitted=list(STAGES),states=80,files=file_hashes(FILES),
              checkpoint_sha256=trained['checkpoint_sha256'],threshold='margin>0 no recalibration')
    out=args.directory
    pin=freeze(out/'plan.json',spec)
    if (out/'summary.json').exists():
        previous=read_json(out/'summary.json')
        if previous['run_digest']!=pin or previous['completed_states']!=80 or previous['status']!='released_complete':
            raise ValueError('Published evaluation belongs to a different or incomplete run')
        return 'already_released'
    verified=verify_run(args.training,args.approval,expected_approval_sha256=TRAIN_AUTH)
    if verified['verified_cells']!=40 or verified['external_evaluation_performed'] is not False:
        raise ValueError('All 40 cells must pass training artifact admission before target is opened')
    if stop.requested:
        return 'paused_before_target'
    device=configure_device('cuda')
    if recorded_environment(device)!=plan['environment']:
        raise ValueError('Same deterministic CUDA FP32 environment required')
    loaded=load_prepared(args.prepared,PREPARED,stopped=lambda:stop.requested)
    if loaded is None:
        return 'paused_before_target'
    data=loaded[0]
    raw=_open_dev(args.archive)
    if sha256(raw).hexdigest()!=TARGET['sha256']:
        raise ValueError('SST-2 dev SHA-256 mismatch')
    panel,_=_encode_dev(raw,data['sst2'].vocab,64,())
    lengths=[len(normalize(text)) for _,text,_ in _tsv_rows(raw)]
    del raw
    labels=panel.labels.numpy()
    if panel.labels.bincount().tolist()!=[428,444] or panel.ids.unique().numel()!=872:
        raise ValueError('Expected complete historical dev membership in original order')
    panel_meta=dict(n=872,label_counts=TARGET['label_counts'],**_input_diagnostics(panel),overlap={},
                    median_raw_length=median(lengths),truncated_rows=sum(n>64 for n in lengths))
    for dom in DOMAINS:
        panel_meta['overlap'][dom]={k:_exact_input_overlap(getattr(data[dom],k),panel,lambda:stop.requested)
                                   for k in ('train','valid')}
    scores={s:{seed:{} for seed in SEEDS} for s in STAGES}
    audits={s:{seed:{} for seed in SEEDS} for s in STAGES}
    epochs={}
    for seed in SEEDS:
        e=epochs.setdefault(str(seed),{})
        for cell in CELLS:
            if stop.requested:
                return 'paused_before_complete_no_scores_published'
            name=f'seed-{seed:02d}/{cell}'
            checkpoint=_read_checkpoint(args.training/name/'resume.pt',trained['checkpoint_sha256'][name])
            job=Job(**plan['cells'][name])
            model=job.model(data['sst2'].vocab_size).to(device).eval()
            e[cell]=checkpoint['best']['epoch']
            for state in STAGES:
                model.load_state_dict(checkpoint['best']['model'] if state=='best' else checkpoint['model'],strict=True)
                margins=_score(model,panel,device,stop)
                if margins is None:
                    return 'paused_before_complete_no_scores_published'
                audit=audit_model(model,panel,64,device,lambda:stop.requested)
                if audit is None or stop.requested:
                    return 'paused_before_complete_no_scores_published'
                # Keep aggregate slot counts and thresholds, not raw predictions or symbol arrays.
                fields=('pos','neg','event','denominator','rate','negative_fraction','near_pos','near_neg')
                dense={s:{'mode':v['mode'],'steps':[{k:st[k] for k in fields} for st in v['steps']],
                           'theta':v['theta'],'window':v['window'],'valid_tokens':v['valid_tokens'],'width':v['width']}
                       for s,v in audit['sites'].items()}
                audits[state][seed][cell]={**{k:audit[k] for k in ('n','correct','nll')},'sites':dense,
                                           'params':int(checkpoint['params'])}
                scores[state][seed][cell]=margins
            del model,checkpoint
        print(f'PE8X evaluation progress: {(seed+1)*8}/80 states; no results yet',flush=True)
    internal=dict(rates=dict(best=verified['selected_rate_exposure_passes'],final=verified['final_rate_exposure_passes']),
                  selected_accuracy_readable=verified['selected_accuracy_readable'])
    states=summarize(scores,labels,audits,internal)
    atomic_json(out/'summary.json',dict(status='released_complete',run_digest=pin,panel=panel_meta,completed_states=80,
                    scored_rows=80*872,epochs=epochs,internal_gates=internal,**states))
    return 'released_complete'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm-authorized-evaluation',required=True,action='store_true')
    for key,value in (('training',f'results/{REVISION}'),('approval','results/pe8x-training-authorization-v1/approval.json'),
                      ('prepared','results/pe8-formal-inputs-v1'),('archive','data/SST-2.zip'),
                      ('directory','results/pe8x-sst2-dev-eval-v1')):
        parser.add_argument('--'+key,default=PROJECT/value,type=Path)
    args=parser.parse_args(argv)
    args.directory=args.directory.resolve()
    for key in ('training','approval','prepared','archive'):
        p=getattr(args,key).resolve(strict=True)
        if p.is_relative_to(args.directory) or args.directory.is_relative_to(p):
            parser.error('The exploratory output must be separated from all original artifacts')
        setattr(args,key,p)
    with single_writer(args.directory),stop_signals() as stop:
        status=_run(args,stop)
    print(f'PE8X historical target: {status}',flush=True)


if __name__=='__main__':
    main()
