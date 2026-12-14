"""Independent PE9 ED v1.0 custody; publish metadata, never corpus rows or scores."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
from tempfile import TemporaryDirectory
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, build_opener

PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT.parent
OUTPUT = PROJECT / 'results' / 'pe9-ed-custody-v1'
PROTOCOL = PROJECT / 'Docs' / 'Plans' / 'PE9_ED_盲态留出协议.md'
PROTOCOL_REF = '../../Docs/Plans/PE9_ED_盲态留出协议.md#L3'
METADATA_REVIEW_REF = '../../Docs/Plans/PE9_留出候选元数据核验.md#L17'
PARLAI_SOURCE = ('https://github.com/facebookresearch/ParlAI/blob/'
                 '9d991a24ea2437f1f1b29b46008e7db324cab3e8/parlai/tasks/empathetic_dialogues/')
LICENSE_PAGE = ('https://github.com/facebookresearch/EmpatheticDialogues/blob/'
                'f6352667bb1547ebeac68cd07932597a49f0167d/LICENSE')
ENDPOINTS = {
    'primary': 'https://parl.ai/downloads/empatheticdialogues/empatheticdialogues.tar.gz',
    'mirror': 'https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz',
}
ARCHIVE_SHA256 = '56f234d77b7dd1f005fd365bb17769cfe346c3c84295b69bc069c8ccb83be03d'
SPLITS = ('train', 'valid', 'test')
HEADER_PREFIX = ['conv_id', 'utterance_idx', 'context', 'prompt']
WIDTHS = (8, 9)
LABELS = {'0': set('afraid terrified anxious ashamed devastated sad disappointed lonely guilty '
                   'disgusted furious angry annoyed'.split()),
          '1': set('joyful content grateful proud excited hopeful caring confident'.split())}
EMOTIONS = LABELS['0'] | LABELS['1'] | set(
    'anticipating apprehensive embarrassed faithful impressed jealous nostalgic prepared '
    'sentimental surprised trusting'.split())
N_PER_CLASS = 4000
SALT = b'PE9-ed-v1:'


class CustodyError(Exception):
    """Only fixed diagnostic codes, split names and aggregate counts can leave the process."""

    def __init__(self, reason, *, split=None, counts=None):
        super().__init__(reason)
        self.split = split
        self.counts = counts
        self.archive_removed = None


class OfficialRedirectOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if newurl not in ENDPOINTS.values():
            raise CustodyError('redirect-not-to-approved-https-endpoint')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def _download(endpoint, destination):
    if endpoint not in ENDPOINTS.values():
        raise CustodyError('unapproved-download-endpoint')
    digest = hashlib.sha256()
    try:
        with build_opener(OfficialRedirectOnly()).open(endpoint, timeout=60) as response:
            final_url = response.geturl()
            if final_url not in ENDPOINTS.values():
                raise CustodyError('unapproved-final-download-endpoint')
            if response.status != 200:
                raise CustodyError('download-not-http-200')
            with destination.open('xb') as output:
                while block := response.read(1024 * 1024):
                    digest.update(block)
                    output.write(block)
    except HTTPError as exc:
        status = exc.code
        exc.close()
        raise CustodyError(f'official-endpoint-http-{status:d}') from None
    except (URLError, TimeoutError, ConnectionError):
        raise CustodyError('official-endpoint-tls-or-transport-failure') from None
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise CustodyError('archive-sha256-mismatch')
    return final_url


@dataclass(repr=False)
class _Conversation:
    split: str
    context: str
    prompt: str
    turns: set[int] = field(default_factory=set)


def _field_line(raw, split):
    try:
        # Remove only a physical line ending, never field whitespace.
        line = raw.removesuffix(b'\n').removesuffix(b'\r').decode('utf-8')
    except UnicodeDecodeError:
        raise CustodyError('invalid-member-utf8', split=split) from None
    if '\r' in line or '\0' in line:
        raise CustodyError('invalid-physical-record', split=split)
    return line.split(',')


def _read_member(stream, split, conversations):
    header = stream.readline()
    names = _field_line(header, split)
    if names[:4] != HEADER_PREFIX:
        raise CustodyError('header-first-four-fields-mismatch', split=split)
    if len(names) not in WIDTHS:
        raise CustodyError('header-field-count-not-8-or-9', split=split)
    digest = hashlib.sha256(header)
    widths = Counter()
    for raw in stream:
        digest.update(raw)
        row = _field_line(raw, split)
        if len(row) not in WIDTHS:
            raise CustodyError('record-field-count-not-8-or-9', split=split)
        widths[str(len(row))] += 1
        conv_id, turn_str, context, prompt_field = row[:4]
        if not conv_id or any(c.isspace() or unicodedata.category(c).startswith('C') or c == '"'
                              for c in conv_id):
            raise CustodyError('invalid-conversation-id', split=split)
        if re.fullmatch(r'[0-9]+', turn_str) is None:
            raise CustodyError('invalid-turn-index', split=split)
        try:
            turn = int(turn_str)
        except ValueError:
            raise CustodyError('invalid-turn-index', split=split) from None
        if turn < 1:
            raise CustodyError('invalid-turn-index', split=split)
        if context not in EMOTIONS:
            raise CustodyError('unrecognized-published-emotion', split=split)
        # Retain original field for exact consistency; decode punctuation for eligibility only.
        if conv_id not in conversations:
            conversations[conv_id] = _Conversation(split, context, prompt_field)
        conv = conversations[conv_id]
        if conv.split != split:
            raise CustodyError('conversation-id-in-multiple-splits', split=split)
        if (conv.context, conv.prompt) != (context, prompt_field):
            raise CustodyError('inconsistent-context-or-prompt', split=split)
        if turn in conv.turns:
            raise CustodyError('duplicate-turn-index', split=split)
        conv.turns.add(turn)
    if not widths:
        raise CustodyError('member-has-no-records', split=split)
    return digest.hexdigest(), {'header_field_count': len(names), 'header_sha256': _hash(header),
                                'row_counts_by_field_count': dict(widths)}


def _inspect(archive_path):
    member_hashes, schema, conversations = {}, {}, {}
    expected = {f'empatheticdialogues/{split}.csv': split for split in SPLITS}
    try:
        with tarfile.open(archive_path, mode='r:gz') as archive:
            members = {}
            for info in archive:
                split = expected.get(info.name.removeprefix('./'))
                if split is None:
                    continue
                if split in members:
                    raise CustodyError('duplicate-required-tar-member', split=split)
                if info.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or info.issparse():
                    raise CustodyError('required-tar-member-not-regular-nonsparse', split=split)
                members[split] = info
            for split in SPLITS:
                if split not in members:
                    raise CustodyError('missing-required-tar-member', split=split)
                with archive.extractfile(members[split]) as stream:
                    member_hashes[split], schema[split] = _read_member(stream, split, conversations)
    except (tarfile.TarError, EOFError, OSError):
        raise CustodyError('unreadable-tar-or-member') from None

    candidates = {label: [] for label in LABELS}
    per_split = {split: dict(conversations=0, blank_prompt=0, outside_mapping=0,
                             blank_prompt_and_outside_mapping=0, eligible_0=0, eligible_1=0)
                 for split in SPLITS}
    for conv_id, conv in conversations.items():
        counts = per_split[conv.split]
        counts['conversations'] += 1
        blank = not conv.prompt.replace('_comma_', ',').strip()
        label = next((k for k, values in LABELS.items() if conv.context in values), None)
        counts['blank_prompt'] += blank
        counts['outside_mapping'] += label is None
        counts['blank_prompt_and_outside_mapping'] += blank and label is None
        if not blank and label is not None:
            key = f'{conv.split}:{conv_id}'.encode('utf-8')
            candidates[label].append(key)
            counts[f'eligible_{label}'] += 1
    eligible = {label: len(keys) for label, keys in candidates.items()}
    if min(eligible.values()) < N_PER_CLASS:
        raise CustodyError('eligible-class-below-4000', counts=eligible)
    selected = []
    for label, keys in candidates.items():
        rank = sorted(keys, key=lambda key: (hashlib.sha256(SALT + key).digest(), key))
        selected.extend((key, int(label)) for key in rank[:N_PER_CLASS])
    sample_hash = _hash(_json([(key.decode('utf-8'), label) for key, label in sorted(selected)]))
    return member_hashes, schema, per_split, eligible, sample_hash


def _path_missing(path):
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    return False


def _acquire_and_inspect(endpoint):
    temp = None
    error = None
    try:
        with TemporaryDirectory(prefix='pe9-ed-custody-') as directory:
            temp = Path(directory).resolve()
            if temp.is_relative_to(REPOSITORY.resolve()):
                raise CustodyError('system-temp-is-inside-repository')
            archive = temp / 'archive.tar.gz'
            final_url = _download(endpoint, archive)
            aggregate = _inspect(archive)
    except CustodyError as exc:
        error = exc
    except KeyboardInterrupt:
        error = CustodyError('custody-interrupted')
    except Exception:
        # Do not forward exception messages, tracebacks or parser locals from this boundary.
        error = CustodyError('unexpected-acquisition-or-custody-failure')
    try:
        removed = temp is not None and _path_missing(temp)
    except OSError:
        raise CustodyError('temporary-directory-removal-unverified') from None
    if temp is not None and not removed:
        raise CustodyError('temporary-directory-removal-unverified') from None
    if error is not None:
        error.archive_removed = removed if temp is not None else None
        raise error from None
    return final_url, aggregate


def _publish(output, panel, evidence):
    # Stage only metadata. Do not create the commitment until all exact evidence bytes are hashed.
    with TemporaryDirectory(prefix='.pe9-ed-metadata-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'bundle'
        stage.mkdir()
        for name, record in evidence.items():
            path = stage / f'{name}_evidence.json'
            path.write_bytes(_json(record) + b'\n')
            panel[f'{name}_evidence_sha256'] = _hash(path.read_bytes())
        (stage / 'commitment.json').write_bytes(_json(panel) + b'\n')
        if not _path_missing(output):
            raise CustodyError('commitment-output-already-exists')
        stage.rename(output)


def commit(*, endpoint, custodian_id, approval_ref, decision_ref, reviewed):
    if (reviewed is not True or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', custodian_id)
            or not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._/:-]{0,199}', ref)
                       for ref in (approval_ref, decision_ref))):
        raise CustodyError('reviewed-independent-authorization-reference-required')
    if not _path_missing(OUTPUT):
        raise CustodyError('commitment-output-already-exists')
    protocol_hash, code_hash = _hash(PROTOCOL.read_bytes()), _hash(Path(__file__).read_bytes())
    final_url, (members, schema, counts, eligible, sample_hash) = _acquire_and_inspect(endpoint)
    try:
        sample_counts = dict.fromkeys(LABELS, N_PER_CLASS)
        panel = {
            'kind': 'pe9-blind-holdout-commitment-v1', 'panel_id': 'pe9-ed-custody-v1',
            'snapshot_url': final_url, 'snapshot_version': 'EmpatheticDialogues v1.0',
            'archive_sha256': ARCHIVE_SHA256, 'member_sha256': _hash(_json(members)),
            'schema_sha256': _hash(_json(schema)), 'selection_code_sha256': code_hash,
            'sample_id_label_sha256': sample_hash, 'holdout_protocol_sha256': protocol_hash,
            'custodian_id': custodian_id, 'eligible_counts': eligible, 'sample_counts': sample_counts,
            'scope': 'metadata-only-embargoed', 'independence_and_rights_verified': True,
            'release_policy': 'independent-authorization-after-full-matrix',
        }
        evidence = {
            'permissions': {
                'license': 'CC BY-NC 4.0', 'publisher_license': LICENSE_PAGE,
                'publisher_build_manifest': PARLAI_SOURCE + 'build.py',
                'publisher_parser': PARLAI_SOURCE + 'agents.py',
                'publication': 'https://doi.org/10.18653/v1/P19-1534',
                'user_confirmation': 'Approved English lived-situation panel for noncommercial research only.',
                'approval_ref': approval_ref, 'decision_ref': decision_ref, 'frozen_approval_record': PROTOCOL_REF,
                'scope': 'Technical acquisition and temporary custody for noncommercial research; any later '
                         'noncommercial inference in this project requires separate evaluation authorization.',
                'requested_https_endpoint': endpoint, 'final_https_endpoint': final_url,
                'archive_sha256': ARCHIVE_SHA256,
            },
            'eligibility': {
                'member_sha256_by_split': members, 'schema_by_split': schema, 'fixed_header_prefix': HEADER_PREFIX,
                'aggregate_by_split': counts, 'eligible_counts': eligible, 'sample_counts': sample_counts,
                'published_task_language': 'en', 'sample_total': sum(sample_counts.values()),
                'digest_rule': 'Canonical compact UTF-8 JSON with Unicode unescaped and object keys sorted.',
            },
            'embargo': {
                'custodian_id': custodian_id, 'frozen_approval_record': PROTOCOL_REF,
                'approval_ref': approval_ref, 'decision_ref': decision_ref, 'prior_access_record': METADATA_REVIEW_REF,
                'audit': ('Independent custody only; the training coordinator confirmed no concurrent formal '
                          'training and no prior PE9 external scoring. The disclosed automatic data-card examples '
                          'were not used for candidate selection, protocol design, fitting, thresholds or scoring. '
                          'Source provenance is distinct; no raw overlap comparison or broad pretraining-exposure '
                          'claim was made at custody.'),
                'temporary_archive': 'System TemporaryDirectory outside the repository; archive only on disk, '
                                     'member streams and selection records only in process memory.',
                'temporary_archive_removed': True,
                'archive_or_rows_in_training_paths': False,
                'custodian_opened_model_training_corpus_scores_or_other_panels': False,
                'trained_or_scored_during_custody': False,
                'published_scope': panel['scope'], 'release_policy': panel['release_policy'],
            },
        }
        _publish(OUTPUT, panel, evidence)
    except CustodyError as exc:
        exc.archive_removed = True
        raise
    except Exception:
        error = CustodyError('metadata-publication-failed')
        error.archive_removed = True
        raise error from None
    return panel


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', choices=ENDPOINTS, default='mirror')
    parser.add_argument('--custodian-id', required=True)
    parser.add_argument('--approval-ref', required=True)
    parser.add_argument('--decision-ref', required=True)
    parser.add_argument('--attest-reviewed', action='store_true')
    args = parser.parse_args(argv)
    try:
        panel = commit(endpoint=ENDPOINTS[args.endpoint], custodian_id=args.custodian_id,
                       approval_ref=args.approval_ref, decision_ref=args.decision_ref, reviewed=args.attest_reviewed)
    except CustodyError as exc:
        report = {'status': 'stopped', 'reason': str(exc), 'temporary_archive_removed': exc.archive_removed}
        if exc.split is not None:
            report['split'] = exc.split
        if exc.counts is not None:
            report['eligible_counts'] = exc.counts
        print(_json(report).decode('utf-8'), file=sys.stderr)
        return 1
    except (Exception, KeyboardInterrupt):
        print('{"status":"stopped","reason":"custody-setup-or-publication-failed"}', file=sys.stderr)
        return 1
    summary = {key: value for key, value in panel.items() if key.endswith(('_sha256', '_counts'))}
    summary.update(commitment_canonical_sha256=_hash(_json(panel)), temporary_archive_removed=True)
    print(_json(summary).decode('utf-8'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
