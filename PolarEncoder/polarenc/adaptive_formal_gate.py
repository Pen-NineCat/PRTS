"""PE9 formal launcher: verify metadata/approval without acquiring or opening a held-out panel."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace
from urllib.parse import urlsplit

from .frozen_probe import SOURCE_DIGEST
from .pilot import PROJECT, digest_object
from .runner import read_json, request_pause, stop_signals

SMOKE_DIGEST = '67a0fc122ba3ba82782e3e066d0bc09a18fcc019b01760fffa954d0f1fe07f5c'
SHA256 = re.compile(r'[a-f0-9]{64}')
APPROVAL_KIND = 'pe9-formal-training-approval-v1'
PANEL_KIND = 'pe9-blind-holdout-commitment-v1'
RELEASE_POLICY = 'independent-authorization-after-full-matrix'
APPROVAL_FIELDS = {'kind', 'revision', 'authority_ref', 'scope', 'source_plan_digest', 'smoke_plan_digest',
                   'panel_commitment_sha256', 'holdout_protocol_sha256', 'max_active_seconds'}
PANEL_FIELDS = {'kind', 'panel_id', 'snapshot_url', 'snapshot_version', 'archive_sha256', 'member_sha256',
                'schema_sha256', 'selection_code_sha256', 'sample_id_label_sha256', 'holdout_protocol_sha256',
                'permissions_evidence_sha256', 'eligibility_evidence_sha256', 'embargo_evidence_sha256',
                'custodian_id', 'eligible_counts', 'sample_counts', 'scope', 'release_policy',
                'independence_and_rights_verified'}


def _is_sha(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', value) is not None


def _is_positive(value):
    return type(value) in (int, float) and 0 < value <= 2**53 and math.isfinite(value)


def validate_approval(approval, panel, *, protocol_bytes):
    """Bind authorization to an exact metadata-only lock.

    True attestations here require independent review of the supporting evidence;
    the launcher verifies consistency, not legal rights or custodian identity.
    """
    if not isinstance(panel, dict) or set(panel) != PANEL_FIELDS or panel['kind'] != PANEL_KIND:
        raise ValueError('Expected only the candidate-independent metadata commitment fields')
    if not isinstance(approval, dict) or set(approval) != APPROVAL_FIELDS or approval['kind'] != APPROVAL_KIND:
        raise ValueError('An exact PE9 formal training approval record is required')
    if any(not _identifier(panel[k]) for k in ('panel_id', 'custodian_id')) or not _identifier(approval['revision']):
        raise ValueError('Invalid revision, panel or custodian identifier')
    if (not isinstance(panel['snapshot_url'], str)
            or (parts := urlsplit(panel['snapshot_url'])).scheme != 'https' or not parts.hostname
            or parts.username is not None or parts.password is not None or parts.query or parts.fragment
            or type(panel['snapshot_version']) is not str or not panel['snapshot_version'].strip()):
        raise ValueError('A fixed candidate version and a credential-free HTTPS provenance URL are required')
    if any(not _is_sha(panel[k]) for k in PANEL_FIELDS if k.endswith('_sha256')):
        raise ValueError('All custodian evidence, sample, protocol and archive hashes must be pinned')
    if panel['scope'] != 'metadata-only-embargoed' or panel['release_policy'] != RELEASE_POLICY:
        raise ValueError('Formal training cannot receive panel text, individual labels, keys or scores')
    if panel['independence_and_rights_verified'] is not True:
        raise ValueError('Independent authorized use and unexposed eligibility are mandatory')
    labels = {'0', '1'}
    for key in ('eligible_counts', 'sample_counts'):
        counts = panel[key]
        if (not isinstance(counts, dict) or set(counts) != labels
                or any(type(v) is not int or v < 4000 for v in counts.values())):
            raise ValueError('The PE9 protocol requires at least 4,000 eligible examples per class')
    if panel['sample_counts'] != dict.fromkeys(labels, 4000):
        raise ValueError('This protocol is locked to 4,000 samples per class')
    if (type(approval['authority_ref']) is not str or not approval['authority_ref'].strip()
            or approval['scope'] != 'formal-training-only-no-panel-release'
            or approval['source_plan_digest'] != SOURCE_DIGEST or approval['smoke_plan_digest'] != SMOKE_DIGEST
            or not _is_positive(approval['max_active_seconds'])):
        raise ValueError('Expected a recorded training-only authority, exact PE2/PE9-S pins, and a finite total budget')
    panel_digest, protocol_sha = digest_object(panel), hashlib.sha256(protocol_bytes).hexdigest()
    if (approval['panel_commitment_sha256'] != panel_digest
            or approval['holdout_protocol_sha256'] != protocol_sha or panel['holdout_protocol_sha256'] != protocol_sha):
        raise ValueError('Approval, protocol and panel commitment do not match')
    return {k: approval[k] for k in ('revision', 'source_plan_digest', 'smoke_plan_digest', 'max_active_seconds',
                                    'panel_commitment_sha256', 'holdout_protocol_sha256')} | {
                                        'authorization_sha256': digest_object(approval)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('train')
    pause = sub.add_parser('pause')
    for p in (run, pause):
        p.add_argument('--directory', type=Path, required=True)
    run.add_argument('--approval', type=Path, required=True, help='Reviewed metadata-only training approval JSON')
    run.add_argument('--commitment', type=Path, required=True, help='Reviewed custodian commitment JSON, no sample rows')
    run.add_argument('--holdout-protocol', type=Path, required=True, help='Locked text of the selection protocol only')
    run.add_argument('--source', type=Path, default=PROJECT / 'results/pe-joint-v1')
    run.add_argument('--smoke', type=Path, default=PROJECT / 'results/pe9-adaptive-smoke-v2')
    run.add_argument('--train', type=Path, default=PROJECT / 'data/SST-2/train.tsv')
    run.add_argument('--device', default='cuda')
    run.add_argument('--minutes', type=float)
    run.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    args.directory = args.directory.resolve(strict=args.command == 'pause')
    if args.command == 'pause':
        if read_json(args.directory / 'plan.json').get('stage') != 'pe9-adaptive-formal':
            parser.error('Choose an existing PE9 formal run directory')
        request_pause(args.directory)
        return
    if args.minutes is not None and not _is_positive(args.minutes):
        parser.error('--minutes must be positive and finite')
    for name in ('approval', 'commitment', 'holdout_protocol', 'source', 'smoke', 'train'):
        path = getattr(args, name).resolve(strict=True)
        if path.is_relative_to(args.directory) or args.directory.is_relative_to(path):
            parser.error('Output must be separate from all reviewed inputs')
        setattr(args, name, path)
    authorization = validate_approval(read_json(args.approval), read_json(args.commitment),
                                      protocol_bytes=args.holdout_protocol.read_bytes())
    # No commitment/authorization/protocol path is passed, only verified digests.
    local = SimpleNamespace(**{k: getattr(args, k) for k in ('directory', 'source', 'smoke', 'train', 'device',
                                                            'minutes', 'resume')})
    from .adaptive_formal import train_matrix
    with stop_signals() as stop:
        result = train_matrix(local, stop, authorization=authorization)
    status_fields = ('status', 'plan_digest', 'active_seconds', 'max_active_seconds', 'total_cells',
                     'complete_cells', 'external_evaluation_performed')
    print(json.dumps({k: result[k] for k in status_fields}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
