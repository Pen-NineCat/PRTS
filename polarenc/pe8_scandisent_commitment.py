"""PE8 ScandiSent custody only: no release, training, inference, or row export."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re
import stat
import sys
from tempfile import TemporaryDirectory, gettempdir
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, build_opener
from zipfile import BadZipFile, ZipFile


PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT.parent
PANEL_ID = 'pe8-scandisent-custody-v1'
OUTPUT = PROJECT / 'results' / PANEL_ID
AUTHOR_COMMIT = '14088c6b71c5efdc988bb0a3b7592ce3cffc4b1a'
DOI = 'https://doi.org/10.23695/kvrz-d087'
ENDPOINTS = {
    'university': 'https://sprakbanken.se/nedladdningar/ScandiSent.zip',
    'author': f'https://raw.githubusercontent.com/timpal0l/ScandiSent/{AUTHOR_COMMIT}/ScandiSent.zip',
}
ARCHIVE_SIZE = 5_412_593
ARCHIVE_GIT_BLOB_SHA1 = '9ac64497e8f2413a3daece64ce6bfb8c89783071'
ARCHIVE_SHA256 = '8ce76b8c85e6d3656db481a00e1fe1b2ee31bf4c901bf58510255cfcced1c620'
MEMBER = 'ScandiSent/en.csv'
MEMBER_SIZE = 3_640_522
PUBLISHED_LABEL_COUNTS = {'0': 5000, '1': 5000}
SAMPLE_COUNTS = {'0': 4000, '1': 4000}
SALT = b'PE8-scandisent-en-v1:'
SCOPE = 'metadata-only-embargoed'
RELEASE_POLICY = 'separate-authorization-after-full-matrix'


@dataclass(frozen=True)
class _Reviewed:
    """Pinned project-relative documents and schema, not supplied by the operator at runtime."""

    protocol_path: str
    protocol_sha256: str
    review_path: str
    review_sha256: str
    member_sha256: str
    header: tuple[str, ...]
    encoding: str
    approval_ref: str
    decision_ref: str


# Archive/directory metadata alone is not permission to access corpus rows. Leave disabled
# until the custodian has the frozen protocol, member pin, affirmative rights/embargo review,
# and explicit authorization to proceed with this snapshot.
REVIEWED: _Reviewed | None = None


class CustodyError(Exception):
    """Fixed diagnostic codes and, where available, aggregate counts only."""

    def __init__(self, reason, *, counts=None):
        super().__init__(reason)
        self.counts = counts
        self.temporary_archive_removed = None


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def _absent(path):
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    return False


def _check_review(custodian_id, attested):
    review = REVIEWED
    if attested is not True or not isinstance(custodian_id, str) or not re.fullmatch(
            r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', custodian_id):
        raise CustodyError('custody-only-attestation-and-custodian-required')
    if review is None:
        raise CustodyError('frozen-custody-review-not-configured')
    if (review.encoding not in ('utf-8', 'utf-8-sig') or review.header.count('text') != 1
            or review.header.count('label') != 1 or len(set(review.header)) != len(review.header)
            or any(not re.fullmatch(r'[0-9a-f]{64}', digest) for digest in (
                review.protocol_sha256, review.review_sha256, review.member_sha256))
            or not review.approval_ref.strip() or not review.decision_ref.strip()):
        raise CustodyError('invalid-frozen-custody-review-configuration')
    for relative, digest in ((review.protocol_path, review.protocol_sha256), (review.review_path, review.review_sha256)):
        try:
            path = (PROJECT / relative).resolve()
            matches = path.is_relative_to((PROJECT / 'Docs').resolve()) and _sha(path.read_bytes()) == digest
        except OSError:
            matches = False
        if not matches:
            raise CustodyError('frozen-protocol-or-review-pin-mismatch')
    return review


class _ApprovedRedirectOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if newurl not in ENDPOINTS.values():
            raise CustodyError('redirect-not-to-approved-https-endpoint')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(endpoint, destination):
    if endpoint not in ENDPOINTS.values():
        raise CustodyError('unapproved-download-endpoint')
    try:
        with build_opener(_ApprovedRedirectOnly()).open(endpoint, timeout=60) as response:
            final_url = response.geturl()
            if final_url not in ENDPOINTS.values():
                raise CustodyError('unapproved-final-download-endpoint')
            if response.status != 200:
                raise CustodyError('download-not-http-200')
            remaining = ARCHIVE_SIZE
            with destination.open('xb') as output:
                while block := response.read(min(remaining + 1, 1024 * 1024)):
                    remaining -= len(block)
                    if remaining < 0:
                        raise CustodyError('archive-size-mismatch')
                    output.write(block)
            if remaining:
                raise CustodyError('archive-size-mismatch')
    except HTTPError as exc:
        exc.close()
        raise CustodyError('official-endpoint-http-failure') from None
    except (URLError, TimeoutError, ConnectionError):
        raise CustodyError('official-endpoint-tls-or-transport-failure') from None
    return final_url


def _verify_archive(path):
    if path.stat().st_size != ARCHIVE_SIZE:
        raise CustodyError('archive-size-mismatch')
    archive_hash = hashlib.sha256()
    git_hash = hashlib.sha1(f'blob {ARCHIVE_SIZE}\0'.encode('ascii'), usedforsecurity=False)
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            archive_hash.update(block)
            git_hash.update(block)
    if archive_hash.hexdigest() != ARCHIVE_SHA256:
        raise CustodyError('archive-sha256-mismatch')
    if git_hash.hexdigest() != ARCHIVE_GIT_BLOB_SHA1:
        raise CustodyError('archive-git-blob-sha1-mismatch')


def _read_pinned_member(path, expected_sha):
    try:
        with ZipFile(path) as archive:
            members = [info for info in archive.infolist() if info.orig_filename == MEMBER]
            if len(members) != 1:
                raise CustodyError('required-member-missing-or-duplicate')
            info = members[0]
            if (info.is_dir() or info.flag_bits & 1 or info.external_attr & 0x10
                    or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG)):
                raise CustodyError('required-member-not-unencrypted-regular-file')
            if info.file_size != MEMBER_SIZE:
                raise CustodyError('member-size-mismatch')
            with archive.open(info) as stream:
                data = stream.read(MEMBER_SIZE + 1)
            if len(data) != MEMBER_SIZE:
                raise CustodyError('member-size-mismatch')
            if _sha(data) != expected_sha:
                raise CustodyError('member-sha256-mismatch')
            return data
    except (BadZipFile, OSError, EOFError, RuntimeError, NotImplementedError):
        raise CustodyError('unreadable-zip-or-member') from None


def _rank_key(record_id):
    return hashlib.sha256(SALT + str(record_id).encode('ascii')).digest(), record_id


def _analyze_member(data, review):
    candidates = {label: [] for label in PUBLISHED_LABEL_COUNTS}
    published = dict.fromkeys(PUBLISHED_LABEL_COUNTS, 0)
    blank_by_label = dict.fromkeys(PUBLISHED_LABEL_COUNTS, 0)
    rows = blank = nonbinary = blank_and_nonbinary = 0
    try:
        with io.TextIOWrapper(io.BytesIO(data), encoding=review.encoding, errors='strict', newline='') as stream:
            reader = csv.reader(stream, dialect='excel', strict=True)
            if tuple(next(reader, ())) != review.header:
                raise CustodyError('csv-header-mismatch')
            text_i, label_i = review.header.index('text'), review.header.index('label')
            for record_id, record in enumerate(reader):
                if len(record) != len(review.header) or any('\0' in field for field in record):
                    raise CustodyError('malformed-csv-record')
                rows += 1
                label = record[label_i]
                is_blank = not record[text_i].strip()
                blank += is_blank
                if label not in candidates:
                    nonbinary += 1
                    blank_and_nonbinary += is_blank
                    continue
                published[label] += 1
                if is_blank:
                    blank_by_label[label] += 1
                    continue
                candidates[label].append(record_id)
    except UnicodeDecodeError:
        raise CustodyError('invalid-member-encoding') from None
    except csv.Error:
        raise CustodyError('malformed-csv-record') from None

    eligible = {label: len(ids) for label, ids in candidates.items()}
    counts = {
        'source_rows': rows, 'published_label_counts': published, 'blank_rows': blank,
        'blank_by_published_label': blank_by_label, 'nonbinary_rows': nonbinary,
        'blank_and_nonbinary_rows': blank_and_nonbinary, 'eligible_counts': eligible,
    }
    if rows != sum(PUBLISHED_LABEL_COUNTS.values()):
        raise CustodyError('published-row-count-mismatch', counts=counts)
    if published != PUBLISHED_LABEL_COUNTS or nonbinary:
        raise CustodyError('published-label-counts-mismatch', counts=counts)
    if any(eligible[label] < n for label, n in SAMPLE_COUNTS.items()):
        raise CustodyError('eligible-class-below-required-size', counts=counts)
    selected = []
    for label, ids in candidates.items():
        selected.extend((record_id, int(label)) for record_id in sorted(ids, key=_rank_key)[:SAMPLE_COUNTS[label]])
    return counts, _sha(_json(sorted(selected)))


def _acquire(endpoint, review):
    temporary = error = None
    try:
        temp_base = Path(gettempdir()).resolve()
        if temp_base.is_relative_to(REPOSITORY.resolve()):
            raise CustodyError('system-temp-is-inside-repository')
        with TemporaryDirectory(prefix='pe8-scandisent-', dir=temp_base) as directory:
            temporary = Path(directory)
            if temporary.resolve().is_relative_to(REPOSITORY.resolve()):
                raise CustodyError('system-temp-is-inside-repository')
            path = temporary / 'ScandiSent.zip'
            final_url = _download(endpoint, path)
            _verify_archive(path)
            aggregate = _analyze_member(_read_pinned_member(path, review.member_sha256), review)
    except CustodyError as exc:
        error = exc
    except KeyboardInterrupt:
        error = CustodyError('custody-interrupted')
    except Exception:
        error = CustodyError('unexpected-acquisition-or-custody-failure')
    if temporary is not None:
        try:
            if not _absent(temporary):
                raise CustodyError('temporary-directory-removal-unverified')
        except OSError:
            raise CustodyError('temporary-directory-removal-unverified') from None
    if error is not None:
        error.temporary_archive_removed = True if temporary is not None else None
        raise error from None
    return final_url, aggregate


def _publish(panel, evidence):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.pe8-scandisent-metadata-', dir=OUTPUT.parent) as staging:
        stage = Path(staging) / 'bundle'
        stage.mkdir()
        for name, record in evidence.items():
            raw = _json(record) + b'\n'
            (stage / f'{name}_evidence.json').write_bytes(raw)
            panel[f'{name}_evidence_sha256'] = _sha(raw)
        (stage / 'commitment.json').write_bytes(_json(panel) + b'\n')
        if not _absent(OUTPUT):
            raise CustodyError('commitment-output-already-exists')
        stage.rename(OUTPUT)


def commit(*, endpoint, custodian_id, attested):
    """Verify the approved native-English snapshot and publish exactly one metadata bundle."""
    review = _check_review(custodian_id, attested)
    if not _absent(OUTPUT):
        raise CustodyError('commitment-output-already-exists')
    selection_code_sha256 = _sha(Path(__file__).read_bytes())
    final_url, (counts, sample_sha) = _acquire(endpoint, review)
    panel = {
        'kind': 'pe8-blind-holdout-commitment-v1', 'panel_id': PANEL_ID,
        'snapshot_url': final_url, 'snapshot_version': f'ScandiSent DOI 10.23695/kvrz-d087; {AUTHOR_COMMIT}',
        'custodian_id': custodian_id, 'archive_sha256': ARCHIVE_SHA256, 'member_sha256': review.member_sha256,
        'selection_code_sha256': selection_code_sha256, 'sample_id_label_sha256': sample_sha,
        'holdout_protocol_sha256': review.protocol_sha256, 'eligible_counts': counts['eligible_counts'],
        'sample_counts': SAMPLE_COUNTS.copy(), 'prior_project_use_excluded': True, 'rights_reviewed': True,
        'scope': SCOPE, 'release_policy': RELEASE_POLICY,
    }
    review_ref = {'review_path': review.review_path, 'review_sha256': review.review_sha256}
    evidence = {
        'permission': {
            **review_ref, 'approval_ref': review.approval_ref, 'decision_ref': review.decision_ref,
            'panel_source': 'ScandiSent native English Trustpilot release', 'publisher_doi': DOI,
            'publisher_release_record': 'https://sprakbanken.se/en/resources/scandisent',
            'approved_scope': 'independent-custody-only-no-training-scoring-or-release',
            'requested_https_endpoint': endpoint, 'final_https_endpoint': final_url,
            'pinned_endpoints': ENDPOINTS, 'archive_bytes': ARCHIVE_SIZE,
            'archive_git_blob_sha1': ARCHIVE_GIT_BLOB_SHA1, 'archive_sha256': ARCHIVE_SHA256,
        },
        'eligibility': {
            **review_ref, 'member_path': MEMBER, 'member_bytes': MEMBER_SIZE, 'member_sha256': review.member_sha256,
            'native_language': 'en', 'encoding': review.encoding, 'header': review.header,
            'aggregate': counts, 'sample_counts': panel['sample_counts'],
            'id_rule': 'Zero-based logical CSV record position after the header, before eligibility filtering.',
            'rank_rule': 'Per label ascending SHA-256 of UTF-8 PE8-scandisent-en-v1: plus decimal ID; ties by numeric ID.',
            'fingerprint_rule': 'SHA-256 of the compact UTF-8 JSON array of integer [id,label] pairs in numeric ID order.',
        },
        'embargo': {
            **review_ref, 'custodian_id': custodian_id, 'decision_ref': review.decision_ref,
            'holdout_protocol_path': review.protocol_path, 'holdout_protocol_sha256': review.protocol_sha256,
            'prior_project_use_excluded': True, 'temporary_archive_removed': True,
            'raw_members_extracted_to_disk': False, 'trained_or_scored_during_custody': False,
            'published_scope': SCOPE, 'release_policy': RELEASE_POLICY,
        },
    }
    try:
        _publish(panel, evidence)
    except CustodyError as exc:
        exc.temporary_archive_removed = True
        raise
    except (Exception, KeyboardInterrupt):
        error = CustodyError('metadata-publication-failed')
        error.temporary_archive_removed = True
        raise error from None
    return panel


class _PrivateArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise CustodyError('invalid-custody-invocation')


def main(argv=None):
    parser = _PrivateArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--endpoint', choices=ENDPOINTS, default='university')
    parser.add_argument('--custodian-id', required=True)
    parser.add_argument('--attest-custody-only', action='store_true',
                        help='Affirm independent custody, reviewed rights and no prior project use; never authorizes release.')
    try:
        args = parser.parse_args(argv)
        panel = commit(endpoint=ENDPOINTS[args.endpoint], custodian_id=args.custodian_id,
                       attested=args.attest_custody_only)
    except CustodyError as exc:
        report = {'status': 'stopped', 'reason': str(exc), 'temporary_archive_removed': exc.temporary_archive_removed}
        if exc.counts is not None:
            report['aggregate'] = exc.counts
        print(_json(report).decode('utf-8'), file=sys.stderr)
        return 1
    except (Exception, KeyboardInterrupt):
        print('{"status":"stopped","reason":"custody-setup-or-publication-failed"}', file=sys.stderr)
        return 1
    summary = {key: value for key, value in panel.items() if key.endswith(('_sha256', '_counts'))}
    summary.update(status='committed', temporary_archive_removed=True)
    print(_json(summary).decode('utf-8'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
