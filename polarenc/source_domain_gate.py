"""PE8F: gate a future explicitly approved formal training run without opening holdout data."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from .adaptive_formal_gate import _identifier, _is_sha
from .pilot import PROJECT, digest_object
from .runner import read_json, request_pause, stop_signals

APPROVAL = 'pe8-formal-training-approval-v1'
COMMITMENT = 'pe8-blind-holdout-commitment-v1'
RELEASE = 'separate-authorization-after-full-matrix'
BUDGET = 18000
APPROVAL_FIELDS = {'kind','revision','scope','authority_ref','prepared_digest','panel_commitment_sha256',
                   'holdout_protocol_sha256','max_active_seconds'}
EVIDENCE = ('permission','eligibility','embargo')
COMMITMENT_FIELDS = {'kind','panel_id','snapshot_url','snapshot_version','custodian_id','archive_sha256','member_sha256',
                     'selection_code_sha256','sample_id_label_sha256','holdout_protocol_sha256','eligible_counts',
                     'sample_counts','prior_project_use_excluded','rights_reviewed','scope','release_policy',
                     *(f'{item}_evidence_sha256' for item in EVIDENCE)}


def authorization(approval, panel, *, protocol_bytes, evidence_bytes, prepared_digest):
    """Validate reviewed records; the caller is responsible for confirming actual rights and scope."""
    if (not isinstance(approval,dict) or set(approval)!=APPROVAL_FIELDS or approval['kind']!=APPROVAL
            or not isinstance(panel,dict) or set(panel)!=COMMITMENT_FIELDS or panel['kind']!=COMMITMENT):
        raise ValueError('PE8 formal training requires explicit approval and a metadata-only custody record')
    if (not _identifier(approval['revision']) or not all(_identifier(panel[k]) for k in ('panel_id','custodian_id'))
            or not isinstance(approval['authority_ref'],str) or not approval['authority_ref'].strip()
            or approval['scope']!='formal-training-only-no-panel-release' or type(approval['max_active_seconds']) is not int
            or approval['max_active_seconds']!=BUDGET or panel['scope']!='metadata-only-embargoed'
            or panel['release_policy']!=RELEASE or panel['rights_reviewed'] is not True
            or panel['prior_project_use_excluded'] is not True):
        raise ValueError('PE8 authority, rights, original blind status or frozen budget is not registered')
    if not isinstance(panel['snapshot_url'],str) or not isinstance(panel['snapshot_version'],str) or not panel['snapshot_version'].strip():
        raise ValueError('Missing fixed target version')
    url=urlsplit(panel['snapshot_url'])
    if url.scheme!='https' or not url.hostname or url.username is not None or url.password is not None or url.query or url.fragment:
        raise ValueError('Use a credential-free HTTPS snapshot provenance URL')
    if panel['sample_counts'] != {'0':4000,'1':4000} or not isinstance(panel['eligible_counts'],dict) \
            or set(panel['eligible_counts'])!={'0','1'} or any(type(v) is not int or v<4000 for v in panel['eligible_counts'].values()):
        raise ValueError('Require 4,000 locked examples and adequate eligible examples per class')
    if any(not _is_sha(v) for key,v in panel.items() if key.endswith('_sha256')) or not _is_sha(prepared_digest):
        raise ValueError('Metadata and preparation require complete SHA-256 pins')
    if set(evidence_bytes)!=set(EVIDENCE) or any(hashlib.sha256(evidence_bytes[k]).hexdigest()!=panel[f'{k}_evidence_sha256'] for k in EVIDENCE):
        raise ValueError('Custody evidence digests do not match')
    hp=hashlib.sha256(protocol_bytes).hexdigest()
    if (approval['prepared_digest']!=prepared_digest or approval['panel_commitment_sha256']!=digest_object(panel)
            or approval['holdout_protocol_sha256']!=hp or panel['holdout_protocol_sha256']!=hp):
        raise ValueError('Training approval does not bind the exact prepared data, panel and protocol')
    return {k:approval[k] for k in ('revision','prepared_digest','panel_commitment_sha256','holdout_protocol_sha256',
                                     'max_active_seconds')} | {'approval_sha256':digest_object(approval)}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    s=parser.add_subparsers(dest='command',required=True)
    for name in ('train','pause'):
        p=s.add_parser(name)
        p.add_argument('--directory',type=Path,required=True)
        if name=='pause': continue
        p.add_argument('--prepared',type=Path,default=PROJECT/'results/pe8-formal-inputs-v1')
        for tag in ('approval','custody','holdout-protocol'):
            p.add_argument('--'+tag,type=Path,required=True)
        p.add_argument('--device',default='cuda')
        p.add_argument('--minutes',type=float)
        p.add_argument('--resume',action='store_true')
    opt=parser.parse_args(argv)
    opt.directory=opt.directory.resolve(strict=opt.command=='pause')
    if opt.command=='pause':
        if read_json(opt.directory/'plan.json').get('stage')!='pe8-source-domain-formal':
            parser.error('Choose a PE8 formal directory')
        request_pause(opt.directory)
        return
    if opt.device not in ('cuda','cuda:0'):
        parser.error('The formal protocol requires the original CUDA FP32 device')
    for key in ('prepared','approval','custody','holdout_protocol'):
        path=getattr(opt,key).resolve(strict=True)
        if path.is_relative_to(opt.directory) or opt.directory.is_relative_to(path):
            parser.error('Output must be separate from reviewed artifacts')
        setattr(opt,key,path)
    pin=digest_object(read_json(opt.prepared/'plan.json'))
    approved=authorization(read_json(opt.approval),read_json(opt.custody/'commitment.json'),
                           protocol_bytes=opt.holdout_protocol.read_bytes(),
                           evidence_bytes={k:(opt.custody/f'{k}_evidence.json').read_bytes() for k in EVIDENCE},
                           prepared_digest=pin)
    params=SimpleNamespace(**{k:getattr(opt,k) for k in ('directory','prepared','device','minutes','resume')})
    from .source_domain_formal import train_matrix
    with stop_signals() as stop:
        result=train_matrix(params,stop,authorization=approved)
    print(json.dumps({k:v for k,v in result.items() if k not in ('checkpoint_sha256','audit_digest','pair_audits')},
                     ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
