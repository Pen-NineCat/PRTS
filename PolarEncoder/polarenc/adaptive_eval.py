"""Authorized one-panel PE9 evaluation. No scores are published until all 80 states are audited."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import pe9_ed_commitment as custody
from .adaptive_eval_seal import seal, unseal
from .adaptive_formal import _Counts, _paired_rates
from .adaptive_formal_verify import _read as verify_matrix
from .adaptive_probe_analysis import ARMS, SEEDS, analyze_correct_counts
from .adaptive_probe_model import AdaptiveProbeJob, PREFIX_STATE_NAMES
from .data import DataSplit, encode_tokens, normalize, prepare
from .frozen_probe import _exact_input_overlap
from .frozen_probe_eval import _input_diagnostics
from .new_domain_review import verify_auc
from .pilot import PROJECT, digest_object, file_hashes, freeze, recorded_environment
from .runner import atomic_file, atomic_json, configure_device, Job, read_json, single_writer, stop_signals
from .yelp_metrics import metrics

FORMAL = 'f0a3488c4d6362da161aac2de642c73028e21206809ef0f627fe24839c21dc77'
COMMITMENT = '55fdff06308e50a2c917c3e6544ff9302683fe53d91d42a293110c6576de8255'
STAGES = ('best', 'final')
N = 8000
PAIRS = (('FS', 'FA'), ('US', 'UA'), ('US', 'FS'), ('UA', 'FA'))
FILES = tuple(f'PolarEncoder/polarenc/{m}.py' for m in (
    'adaptive_eval', 'adaptive_eval_seal', 'pe9_ed_commitment', 'adaptive_formal_verify', 'adaptive_formal',
    'adaptive_probe_analysis', 'yelp_metrics', 'new_domain_review', 'frozen_probe_eval'))


def _file_sha(path):
    if path.resolve(strict=True) != path:
        raise ValueError('Input unexpectedly redirects')
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _gates(args, device):
    panel, approval = (read_json(args.custody / f) for f in ('commitment.json', 'formal-training-approval.json'))
    plan, summary = (read_json(args.formal / f) for f in ('plan.json', 'summary.json'))
    auth = plan['authorization']
    if (digest_object(plan) != FORMAL or digest_object(panel) != COMMITMENT
            or auth['panel_commitment_sha256'] != COMMITMENT or digest_object(approval) != auth['authorization_sha256']
            or _file_sha(custody.PROTOCOL) != panel['holdout_protocol_sha256']
            or panel['holdout_protocol_sha256'] != auth['holdout_protocol_sha256']
            or _file_sha(Path(custody.__file__).resolve()) != panel['selection_code_sha256'] or panel['sample_counts'] != {'0': 4000, '1': 4000}
            or plan['environment'] != recorded_environment(device)):
        raise ValueError('Original formal plan, environment and panel commitment are required')
    for kind in ('permissions', 'eligibility', 'embargo'):
        if _file_sha(args.custody / f'{kind}_evidence.json') != panel[kind + '_evidence_sha256']:
            raise ValueError('Original custody evidence has changed')
    eligibility = read_json(args.custody / 'eligibility_evidence.json')
    evidence = verify_matrix(args.formal, args.source)
    if evidence['run_digest'] != FORMAL or evidence['independent_cells_verified'] != 40:
        raise ValueError('Full formal matrix audit required before any panel retrieval')
    data = prepare(args.train, stage='formal')
    if data.fingerprint != plan['data_fingerprint']:
        raise ValueError('Original SST-2 vocabulary and training split required')
    return panel, eligibility, plan, summary, evidence, data


def _selection(conversations):
    candidates = {y: [] for y in custody.LABELS}
    for id_, record in conversations.items():
        context = record.context
        text = record.prompt.replace('_comma_', ',')
        if not text.strip():
            continue
        for label in custody.LABELS:
            if context in custody.LABELS[label]:
                key = f'{record.split}:{id_}'.encode('utf-8')
                candidates[label].append((key, text))
                break
    eligible = {y: len(items) for y, items in candidates.items()}
    if min(eligible.values()) < custody.N_PER_CLASS:
        raise ValueError('Sealed selection has insufficient samples')
    selected = []
    for label, items in candidates.items():
        ordered = sorted(items, key=lambda item: (hashlib.sha256(custody.SALT + item[0]).digest(), item[0]))
        selected.extend((key, int(label), text) for key, text in ordered[:custody.N_PER_CLASS])
    return sorted(selected), eligible


def _load_panel(attestation, eligibility, data):
    conversations, members, schema = {}, {}, {}
    with TemporaryDirectory(prefix='pe9-ed-eval-') as temp:
        base = Path(temp).resolve()
        if base.is_relative_to(custody.REPOSITORY.resolve()):
            raise ValueError('External archive cannot be stored inside the project')
        path = base / 'panel.tar.gz'
        custody._download(attestation['snapshot_url'], path)
        if _file_sha(path) != attestation['archive_sha256']:
            raise ValueError('Original archive digest differs')
        with tarfile.open(path, 'r:gz') as arc:
            allowed = {f'empatheticdialogues/{s}.csv': s for s in custody.SPLITS}
            found = {}
            for item in arc:
                split = allowed.get(item.name.removeprefix('./'))
                if split is None:
                    continue
                if split in found or item.issparse() or item.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
                    raise ValueError('External archive contains an invalid expected member')
                found[split] = item
            if found.keys() != set(custody.SPLITS):
                raise ValueError('External archive is missing a pinned member')
            for split in custody.SPLITS:
                with arc.extractfile(found[split]) as f:
                    members[split], schema[split] = custody._read_member(f, split, conversations)
    picked, eligible = _selection(conversations)
    if (members != eligibility['member_sha256_by_split'] or schema != eligibility['schema_by_split']
            or digest_object(members) != attestation['member_sha256'] or digest_object(schema) != attestation['schema_sha256']
            or eligible != attestation['eligible_counts'] or len(picked) != N or digest_object(
                [(key.decode('utf-8'), y) for key, y, _ in picked]) != attestation['sample_id_label_sha256']):
        raise ValueError('Archive selection does not reproduce the sealed label/key order')
    encoded, masks, labels, lens = [], [], [], []
    for _, y, text in picked:
        tokens = normalize(text)
        x, mask = encode_tokens(tokens, data.vocab)
        encoded.append(x)
        masks.append(mask)
        labels.append(y)
        lens.append(len(tokens))
    del picked, conversations
    panel = DataSplit(torch.arange(N), torch.tensor(encoded, dtype=torch.long), torch.tensor(masks, dtype=torch.bool),
                      torch.tensor(labels, dtype=torch.long))
    info = dict(n=N, label_counts=attestation['sample_counts'], median_raw_length=median(lens),
                raw_tokens=sum(lens), truncated_rows=sum(x > 64 for x in lens),
                truncated_tokens=sum(max(0, x - 64) for x in lens), empty_rows=lens.count(0),
                archive_removed=not path.exists(), **_input_diagnostics(panel))
    if not info['archive_removed']:
        raise ValueError('Temporary external archive was not removed')
    for key, split in (('training', data.train), ('selection', data.valid)):
        info[f'exact_encoded_{key}_overlap_rows'] = _exact_input_overlap(split, panel, lambda: False)
    return panel, info


@torch.inference_mode()
def _score(model, original, panel, device, stop):
    tally = _Counts(4, 128)
    all_margins, argmax = [], []
    for i in range(0, len(panel.ids), 64):
        if stop.requested:
            return None
        x, mask = panel.tokens[i:i+64].to(device), panel.mask[i:i+64].to(device)
        logits, _, details = model(x, mask, details=True)
        source_raw, _ = original.prefix_raw_events(x, mask)
        if not bool(logits.isfinite().all()):
            raise ValueError('Nonfinite model scores on the blinded panel')
        tally.add(details, mask, source_raw)
        logits = logits.cpu().double()
        margin = logits[:, 1] - logits[:, 0]
        if not torch.equal((margin > 0).long(), logits.argmax(dim=1)):
            raise ValueError('Margin disagrees with original argmax')
        all_margins.extend(margin.tolist())
        argmax.extend(logits.argmax(dim=1).tolist())
    if stop.requested:
        return None
    return dict(margins=all_margins, activity=tally.report(model), argmax_sha256=digest_object(argmax))


def _sealed_cell(path, key, score=None):
    if path.resolve() != path:
        raise ValueError('Staged cell redirects')
    if score is not None:
        payload = dict(key=key, score=score, digest=digest_object(score))
        cipher = seal(json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
        atomic_file(path, lambda f: f.write(cipher))
        return score
    payload = json.loads(unseal(path.read_bytes()))
    if payload['key'] != key or digest_object(payload['score']) != payload['digest']:
        raise ValueError('Staged private score does not match the frozen cell')
    return payload['score']


def summarize(scores, labels, internal):
    if (set(scores) != set(STAGES) or labels.shape != (N,) or set(labels.tolist()) != {0, 1}
            or int((labels == 1).sum()) != N // 2
            or any(set(scores[s]) != set(SEEDS) or any(set(x) != set(ARMS) for x in scores[s].values()) for s in STAGES)):
        raise ValueError('Cannot release a partial external evaluation')
    result = {}
    for stage in STAGES:
        rows, pairs_by_seed, correct_by_seed = [], {}, {}
        for seed in SEEDS:
            joined = scores[stage][seed]
            correct, cell = {}, {}
            counts = {a: joined[a]['activity'] for a in ARMS}
            if len({x['denominator_per_slot'] for x in counts.values()}) != 1:
                raise ValueError('All arms require the same effective event denominator')
            exposure = _paired_rates(counts)
            pairs_by_seed[str(seed)] = exposure
            for arm, row in joined.items():
                m = np.asarray(row['margins'], dtype=np.float64)
                val = metrics(m, labels)
                hits = (m > 0) == labels.astype(bool)
                correct[arm] = hits
                if (val['correct'] != int(hits.sum()) or verify_auc(m, labels) != val['roc_auc']
                        or digest_object((m > 0).astype(int).tolist()) != row['argmax_sha256']):
                    raise ValueError('Independent count, average-rank AUROC or argmax audit failed')
                c = val['correct_by_label']
                n0, n1 = (int(np.count_nonzero(labels == y)) for y in (0, 1))
                val.update(negative_recall=c['0']/n0, positive_recall=c['1']/n1,
                           positive_rate=val['predicted_positive']/N, balanced_accuracy=.5*(c['0']/n0+c['1']/n1))
                cell[arm] = dict(metrics=val, activity=row['activity'], margin_digest=digest_object(row['margins']))
            wins = {f'{a}/{b}': dict(first_only=int((correct[a] & ~correct[b]).sum()),
                                     second_only=int((correct[b] & ~correct[a]).sum())) for a,b in PAIRS}
            for a, b in PAIRS:
                w = wins[f'{a}/{b}']
                if w['first_only'] - w['second_only'] != cell[a]['metrics']['correct'] - cell[b]['metrics']['correct']:
                    raise ValueError('Paired-win audit disagrees with original decision counts')
            rows.append(dict(seed=seed, arms=cell, wins=wins))
            correct_by_seed[seed] = {a: v['metrics']['correct'] for a, v in cell.items()}
        rate_gate = internal['controlled'][stage] and all(v['passes'] for v in pairs_by_seed.values())
        readable = internal['fs_readable'] and mean(x['FS'] for x in correct_by_seed.values())/N >= .60
        analysis = analyze_correct_counts(correct_by_seed, n=N, controlled_exposure=rate_gate, readable_baseline=readable)
        keys = ('accuracy','positive_recall','negative_recall','positive_rate','balanced_accuracy','roc_auc','nll')
        levels = {a: {k: mean(r['arms'][a]['metrics'][k] for r in rows) for k in keys} for a in ARMS}
        result[stage] = dict(analysis=analysis, metrics=levels, rows=rows, paired_rate=pairs_by_seed,
                             external_readable=levels['FS']['accuracy'] >= .60)
    return result


def _run(args, stop):
    device = configure_device(args.device)
    attestation, eligibility, plan, trained, evidence, data = _gates(args, device)
    env = plan['environment']
    spec = dict(stage='pe9-ed-evaluation', formal_run_digest=FORMAL, panel_commitment_sha256=COMMITMENT,
                authority='user consent: 同意一次性评估 (2026-12-09 Asia/Shanghai)', panel_scope='noncommercial',
                sample_sha256=attestation['sample_id_label_sha256'], files=file_hashes(FILES), environment=env,
                training_summary_sha256=_file_sha(args.formal/'summary.json'), training_hashes=trained['checkpoint_sha256'],
                rows=40, states=['best','final'], publish='after all 80 states only')
    out = args.directory
    run = freeze(out / 'plan.json', spec)
    if (out/'summary.json').exists():
        saved = read_json(out/'summary.json')
        if saved.get('run_digest') != run or saved.get('completed_states') != 80:
            raise ValueError('Released summary does not match the full planned scope')
        return 'already_released', 80
    if stop.requested:
        return 'paused', 0
    panel, metadata = _load_panel(attestation, eligibility, data)
    scores = {state: {seed:{} for seed in SEEDS} for state in STAGES}
    count = 0
    for row in evidence['rows']:
        seed = row['seed']
        if stop.requested:
            return 'paused', count
        prior = plan['source']['cells'][str(seed)]
        ppath = args.source / prior['name'] / 'resume.pt'
        if _file_sha(ppath) != prior['checkpoint_sha256']:
            raise ValueError('Original prefix checkpoint changed since admission')
        src = torch.load(ppath, map_location='cpu', weights_only=True)['best']['model']
        prefix = {k:src[k] for k in PREFIX_STATE_NAMES}
        # Architecture is frozen in the verified PE2/PE9 plans; the prefix includes all fixed windows.
        job = Job(seed=seed, regularizer=.20, embed='signed', epochs=6)
        original = AdaptiveProbeJob(job,prefix,'FS',4200+seed).model(data.vocab_size).eval().to(device)
        for arm in ARMS:
            if stop.requested:
                return 'paused', count
            name = f'seed-{seed:02d}/{arm}'
            cp = args.formal/name/'resume.pt'
            if _file_sha(cp) != trained['checkpoint_sha256'][name]:
                raise ValueError('State changed since independent matrix admission')
            record = torch.load(cp, map_location='cpu', weights_only=True)
            model = AdaptiveProbeJob(job,prefix,arm,4200+seed).model(data.vocab_size).eval().to(device)
            for state in STAGES:
                if stop.requested:
                    return 'paused', count
                path = out/'private-staged'/f'seed-{seed:02d}-{arm}-{state}.dpapi'
                key = dict(run=run, seed=seed, arm=arm, state=state, file_sha256=trained['checkpoint_sha256'][name])
                if path.exists():
                    score = _sealed_cell(path,key)
                else:
                    model.load_state_dict(record['best']['model'] if state=='best' else record['model'])
                    score = _score(model,original,panel,device,stop)
                    if score is None:
                        return 'paused', count
                    _sealed_cell(path,key,score)
                scores[state][seed][arm]=score
                count+=1
            del model, record
        del original, prefix, src
        print(f'Sealed evaluation progress: {count}/80 states; no scores released',flush=True)
    internal = dict(fs_readable=trained['internal']['fs_readable'], controlled={s:all(
        v[s]['passes'] for v in trained['pair_audits'].values()) for s in STAGES})
    result=summarize(scores,panel.labels.numpy(),internal)
    atomic_json(out/'summary.json',dict(status='released_complete',run_digest=run,completed_states=count,model_cells=40,
                                       sample=metadata,internal_gates=internal,best=result['best'],final=result['final'],
                                       evaluated_margins=count*N, selected_epochs={str(r['seed']):{a:v['best_epoch'] for a,v in r['arms'].items()} for r in evidence['rows']}))
    return 'released_complete', count


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name, path in (('formal','results/pe9-adaptive-formal-v1'),('source','results/pe-joint-v1'),
                       ('custody','results/pe9-ed-custody-v1'),('train','data/SST-2/train.tsv'),
                       ('directory','results/pe9-ed-eval-v1')):
        parser.add_argument('--'+name,type=Path,default=PROJECT/path)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--confirm-authorized-release',action='store_true',required=True)
    args=parser.parse_args(argv)
    args.directory=args.directory.resolve()
    for name in ('formal','source','custody','train'):
        path=getattr(args,name).resolve(strict=True)
        if path.is_relative_to(args.directory) or args.directory.is_relative_to(path):
            parser.error('Evaluation outputs must be separate from all frozen inputs')
        setattr(args,name,path)
    try:
        with single_writer(args.directory), stop_signals() as stop:
            status,count=_run(args,stop)
    except custody.CustodyError as exc:
        parser.exit(1,f'Blinded archive validation failed: {exc}\n')
    print(f'PE9 evaluation: {status}; {count}/80 states',flush=True)


if __name__=='__main__':
    main()
