"""Independent PE8X training gate for the already-read SST-2 dev target. No target I/O."""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from .pilot import PROJECT, digest_object, file_hashes
from .runner import read_json, request_pause, stop_signals
from .source_domain_gate import BUDGET

REVISION = 'pe8-sst2-dev-exploration-v1'
DESIGN = 'PolarEncoder/Docs/Plans/PE8X_Amazon主训练与SST2跨域对照.md'
PREPARED = 'e66927709dba177b558c8a5dfa6f6a137e27c639cabf9b3885c218c234325a25'
KIND = 'pe8x-exploratory-training-approval-v1'
SCOPE = 'exploratory-training-only-no-evaluation'
TARGET = dict(kind='pe8x-historical-target-v1', usage='exploratory-only-already-revealed',
              member='SST-2/dev.tsv', sha256='54a9c12c77e402fc14d6a66a506f24d999f596b0176eb777c972cccc2f9cc4b0',
              selection='entire official member in file order', label_counts={'0':428,'1':444},
              release='separate-authorization-after-full-matrix')


def training_binding():
    pins = file_hashes((DESIGN, 'PolarEncoder/polarenc/source_domain_sst2_gate.py',
                        'PolarEncoder/polarenc/source_domain_analysis.py'))
    return dict(kind=KIND, revision=REVISION, scope=SCOPE, prepared_digest=PREPARED,
                historical_target_digest=digest_object(TARGET), protocol_sha256=pins[DESIGN],
                implementation_digest=digest_object(pins), max_active_seconds=BUDGET)


def authorize(approval):
    expected = training_binding()
    if (type(approval) is not dict or set(approval) != set(expected) | {'authority_ref'}
            or any(approval[k] != v for k,v in expected.items())
            or type(approval['max_active_seconds']) is not int
            or type(approval['authority_ref']) is not str or not approval['authority_ref'].strip()):
        raise ValueError('Explicit PE8X training approval must bind this historical target, frozen inputs and protocol')
    # Legacy opaque runner slots: this is a historical target digest, NOT a blind panel promise.
    return dict(revision=REVISION, prepared_digest=PREPARED, max_active_seconds=BUDGET,
                panel_commitment_sha256=expected['historical_target_digest'],
                holdout_protocol_sha256=expected['protocol_sha256'], approval_sha256=digest_object(approval))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='action', required=True)
    modes.add_parser('binding', help='Display required pins, not a training approval')
    for mode in ('train','pause'):
        sub = modes.add_parser(mode)
        sub.add_argument('--directory',type=Path,default=PROJECT/'results'/REVISION)
        if mode=='train':
            sub.add_argument('--approval',type=Path,required=True)
            sub.add_argument('--prepared',type=Path,default=PROJECT/'results/pe8-formal-inputs-v1')
            sub.add_argument('--minutes',type=float)
            sub.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv)
    if args.action=='binding':
        import json
        print(json.dumps(training_binding(),indent=2))
        return
    out=args.directory.resolve(strict=args.action=='pause')
    if args.action=='pause':
        plan=read_json(out/'plan.json')
        if plan['stage']!='pe8-source-domain-formal' or plan['authorization']['revision']!=REVISION:
            parser.error('Choose a PE8X exploratory training directory')
        request_pause(out)
        return
    for src in (args.approval,args.prepared):
        src=src.resolve(strict=True)
        if src.is_relative_to(out) or out.is_relative_to(src):
            parser.error('Training output must not contain or coincide with inputs')
    approval=authorize(read_json(args.approval.resolve(strict=True)))
    prepared=args.prepared.resolve(strict=True)
    from .source_domain_formal import train_matrix
    with stop_signals() as stop:
        result=train_matrix(SimpleNamespace(directory=out,prepared=prepared,device='cuda',
                                           minutes=args.minutes,resume=args.resume),stop,authorization=approval)
    print(f"PE8X: {result['status']}; {result['complete_cells']}/{result['total_cells']} completed; no external evaluation")


if __name__=='__main__':
    main()
