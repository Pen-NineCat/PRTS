"""PE2/PE3 holdout: verify the complete formal run before reading official dev."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import zipfile

import torch

from .data import DataSplit, encode_tokens, normalize, prepare
from .pilot import (GRID, ROOT, SOURCE, SOURCE_SHA256, TRACK_FILES, TRAIN_SHA256,
                    cell_config, digest_object, file_hashes, freeze, recorded_environment)
from .runner import (Job, atomic_json, best_model, configure_device, read_checkpoint, read_json,
                     single_writer, stop_signals)

DEV_MEMBER = 'SST-2/dev.tsv'
SEEDS = tuple(range(10))
PE2_ARMS = (('binary', 'binary'), ('magnitude', 'binary'), ('signed', 'binary'))
JOINT_ARMS = PE2_ARMS + (('binary', 'signed'), ('signed', 'signed'))
ARM_NAMES = dict(zip(JOINT_ARMS, ('BB', 'MB', 'SB', 'BS', 'SS'), strict=True))
DELTA_PP = .5
T95_DF9 = 2.2621571628540993
_SHA256 = re.compile(r'[0-9a-f]{64}')
_PE3_PLAN = 'PolarEncoder/Docs/Plans/PE3_符号位置实验方案.md'

# Integer coefficients are applied to correct counts before division by the common n.
PE2_CONTRASTS = {
    'signed_minus_magnitude': {'SB': 1, 'MB': -1},
    'signed_minus_binary': {'SB': 1, 'BB': -1},
    'magnitude_minus_binary': {'MB': 1, 'BB': -1},
}
PE3_CONTRASTS = {
    'embed_only_minus_deep_only': {'SB': 1, 'BS': -1},
    'embed_given_binary_deep': {'SB': 1, 'BB': -1},
    'embed_given_signed_deep': {'SS': 1, 'BS': -1},
    'deep_given_binary_embed': {'BS': 1, 'BB': -1},
    'deep_given_signed_embed': {'SS': 1, 'SB': -1},
    'interaction': {'SS': 1, 'SB': -1, 'BS': -1, 'BB': 1},
}


def required_files(joint):
    names = set(TRACK_FILES) | {
        f'PolarEncoder/polarenc/{name}.py' for name in ('formal', 'holdout', 'replay')
    }
    return names | {_PE3_PLAN} if joint else names


def _formal_jobs(cells):
    if not isinstance(cells, list) or len(cells) not in (30, 50):
        raise ValueError('Expected the complete 30-cell PE2 or 50-cell joint formal matrix')
    arms = JOINT_ARMS if len(cells) == 50 else PE2_ARMS
    jobs, regularizer = {}, None
    for cell in cells:
        if not isinstance(cell, dict):
            raise ValueError('Formal cells must be flat Job records')
        seed, reg = cell.get('seed'), cell.get('regularizer')
        pair = (cell.get('embed'), cell.get('deep'))
        if type(seed) is not int or seed not in SEEDS or pair not in arms:
            raise ValueError('Unexpected seed or embed/deep arm in the formal matrix')
        if type(reg) is not float or reg not in GRID or (regularizer is not None and reg != regularizer):
            raise ValueError('Formal cells must share one regularizer from the frozen PE1 grid')
        regularizer = reg
        job = Job(seed=seed, regularizer=reg, embed=pair[0], deep=pair[1], epochs=6)
        if digest_object(cell) != digest_object(asdict(job)):
            raise ValueError('Formal Job configuration differs from the preregistered configuration')
        if (seed, pair) in jobs:
            raise ValueError('Duplicate seed/arm in the formal matrix')
        jobs[seed, pair] = job
    return [jobs[seed, pair] for seed in SEEDS for pair in arms]


def _verify_source_files(files, joint):
    if not isinstance(files, dict) or not required_files(joint) <= files.keys():
        raise ValueError('Formal plan lacks required frozen source/analysis hashes')
    for name, expected in files.items():
        path = PurePosixPath(name)
        if (path.is_absolute() or path.as_posix() != name or '..' in path.parts
                or '\\' in name or ':' in name or not (name == '.python-version' or
                                                       path.suffix in {'.py', '.md', '.toml', '.lock'})):
            raise ValueError(f'Invalid source path in formal plan: {name!r}')
        local = ROOT / name
        if local.resolve() != local or not isinstance(expected, str) or not _SHA256.fullmatch(expected):
            raise ValueError(f'Invalid source path or SHA-256 in formal plan: {name!r}')
    actual = file_hashes(files)
    if actual != files:
        changed = sorted(name for name in files if actual[name] != files[name])
        raise ValueError(f'Frozen source hashes differ: {", ".join(changed)}')


def _sha_stream(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


def _verified_checkpoint(directory, identity, expected_sha):
    path = directory / 'resume.pt'
    if path.resolve() != path:
        raise ValueError(f'Frozen checkpoint must not redirect outside its cell: {path}')
    with path.open('rb') as handle:
        if _sha_stream(handle) != expected_sha:
            raise ValueError(f'Frozen checkpoint SHA-256 mismatch: {path}')
    checkpoint = read_checkpoint(directory, identity, complete=True)
    if checkpoint.get('complete') is not True or not isinstance(checkpoint.get('best'), dict):
        raise ValueError(f'Completed training and best model required: {directory}')
    if not isinstance(checkpoint['best'].get('model'), dict) or not checkpoint['best']['model']:
        raise ValueError(f'Best checkpoint has no model state: {directory}')
    return checkpoint


def _read_formal(directory):
    plan = read_json(directory / 'plan.json')
    if (not isinstance(plan, dict) or type(plan.get('version')) is not int
            or plan['version'] != 1 or plan.get('stage') != 'formal'):
        raise ValueError('Holdout requires formal plan version 1')
    jobs = _formal_jobs(plan.get('cells'))
    plan_digest = digest_object(plan)
    summary = read_json(directory / 'summary.json')
    if (not isinstance(summary, dict) or summary.get('status') != 'ready_for_holdout'
            or summary.get('plan_digest') != plan_digest or type(summary.get('complete_cells')) is not int
            or summary['complete_cells'] != len(jobs)):
        raise ValueError('Formal summary must be ready_for_holdout for the entire frozen matrix')
    checksums = summary.get('checkpoint_sha256')
    if (not isinstance(checksums, dict) or checksums.keys() != {cell_config(job) for job in jobs}
            or any(not isinstance(sha, str) or not _SHA256.fullmatch(sha) for sha in checksums.values())):
        raise ValueError('Formal summary must provide one checkpoint SHA-256 per frozen cell')
    audits_pass = summary.get('audits_pass')
    if 'audits_pass' in summary and type(audits_pass) is not bool:
        raise ValueError('Formal audits_pass must be a boolean when present')
    families = ('pe2', 'pe3') if len(jobs) == 50 else ('pe2',)
    audit_pass_by_family = summary.get('audit_pass_by_family', dict.fromkeys(families, audits_pass))
    if 'audit_pass_by_family' in summary and (
        not isinstance(audit_pass_by_family, dict) or audit_pass_by_family.keys() != set(families)
        or any(type(value) is not bool for value in audit_pass_by_family.values())
        or (audits_pass is not None and all(audit_pass_by_family.values()) != audits_pass)
    ):
        raise ValueError('Formal audit status by family disagrees with the frozen matrix or overall audit')
    if 'source' in plan:
        expected = {'archive': SOURCE, 'archive_sha256': SOURCE_SHA256,
                    'member': 'SST-2/train.tsv', 'train_sha256': TRAIN_SHA256}
        if not isinstance(plan['source'], dict) or any(plan['source'].get(k) != v for k, v in expected.items()):
            raise ValueError('Frozen data source does not match official GLUE SST-2')
    _verify_source_files(plan.get('files'), len(jobs) == 50)
    return plan, plan_digest, jobs, checksums, audits_pass, audit_pass_by_family


def _tsv_rows(raw):
    lines = raw.split(b'\n')
    if lines[-1] == b'':
        lines.pop()
    if not lines or lines[0].removesuffix(b'\r') != b'sentence\tlabel':
        raise ValueError('Expected the exact SST-2 TSV header sentence<TAB>label')
    for row_id, line in enumerate(lines[1:], start=2):
        fields = line.removesuffix(b'\r').split(b'\t')
        if len(fields) != 2 or fields[1] not in {b'0', b'1'}:
            raise ValueError(f'SST-2 row {row_id}: expected one tab and a binary label')
        yield row_id, fields[0].decode('utf-8'), int(fields[1])


def _training_texts(path, train_ids):
    # Re-read official train, not an encoded cache: UNKs and truncation cannot define overlap.
    path = Path(path).resolve(strict=True)
    if path.name != 'train.tsv':
        raise ValueError('Overlap must use the verified original train.tsv')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA256:
        raise ValueError('Original train.tsv SHA-256 mismatch during overlap preparation')
    remaining = set(train_ids)
    texts = set()
    for row_id, text, _ in _tsv_rows(raw):
        if row_id in remaining:
            texts.add(normalize(text))
            remaining.remove(row_id)
    if remaining:
        raise ValueError('Frozen internal training IDs do not index the original train.tsv')
    return texts


def _open_dev(archive):
    archive = Path(archive).resolve(strict=True)
    if archive.suffix.lower() != '.zip':
        raise ValueError('--archive must point to the original SST-2 ZIP, not an extracted split')
    with archive.open('rb') as handle:
        if _sha_stream(handle) != SOURCE_SHA256:
            raise ValueError('Official SST-2 archive SHA-256 mismatch')
        handle.seek(0)
        with zipfile.ZipFile(handle) as package, package.open(DEV_MEMBER, 'r') as dev:
            return dev.read()


def _encode_dev(raw, vocab, max_len, training_texts):
    ids, tokens, masks, labels, overlap_ids, overlap_texts = [], [], [], [], [], set()
    for row_id, text, label in _tsv_rows(raw):
        text = normalize(text)
        if text in training_texts:
            overlap_ids.append(row_id)
            overlap_texts.add(text)
        token_ids, mask = encode_tokens(text, vocab, max_len=max_len)
        ids.append(row_id)
        tokens.append(token_ids)
        masks.append(mask)
        labels.append(label)
    if not ids:
        raise ValueError('Official dev must contain labelled samples')
    split = DataSplit(torch.tensor(ids, dtype=torch.long, device='cpu'),
                      torch.tensor(tokens, dtype=torch.long, device='cpu'),
                      torch.tensor(masks, dtype=torch.bool, device='cpu'),
                      torch.tensor(labels, dtype=torch.long, device='cpu'))
    overlap = {'scope': 'internal training IDs only; exact full normalized token sequences',
               'matched_dev_rows': len(overlap_ids), 'matched_normalized_texts': len(overlap_texts),
               'matched_dev_ids': overlap_ids}
    return split, overlap


@torch.inference_mode()
def _predictions(model, split, batch_size, device, stop):
    result = []
    for start in range(0, len(split.ids), batch_size):
        if stop.requested:
            return None
        batch = slice(start, start + batch_size)
        logits, _ = model(split.tokens[batch].to(device), split.mask[batch].to(device))
        if logits.shape != (len(split.ids[batch]), 2) or not bool(torch.isfinite(logits).all()):
            raise ValueError('Expected two finite holdout logits per sample')
        result.extend(logits.argmax(dim=1).tolist())
    return result


def _cell_result(metadata, ids, labels, predictions):
    samples = [{'id': i, 'prediction': p, 'correct': p == y}
               for i, y, p in zip(ids, labels, predictions, strict=True)]
    return {**metadata, 'n': len(samples), 'correct': sum(x['correct'] for x in samples),
            'samples': samples}


def _resume_cell(path, metadata, ids, labels):
    saved = read_json(path)
    try:
        predictions = [row['prediction'] for row in saved['samples']]
        valid = (all(type(p) is int and p in (0, 1) for p in predictions)
                 and digest_object(saved) == digest_object(_cell_result(metadata, ids, labels, predictions)))
    except (KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(f'Saved holdout cell metadata or predictions do not match: {path}')
    return saved


def practical_decision(ci95_pp):
    lower, upper = ci95_pp
    if lower > DELTA_PP:
        return 'practical_advantage'
    if upper < -DELTA_PP:
        return 'reverse_advantage'
    if lower > -DELTA_PP and upper < DELTA_PP:
        return 'approximately_equivalent'
    return 'inconclusive'


def _contrast(counts_by_seed, n, coefficients, *, primary=False, descriptive=False):
    if n == 0:
        return None
    diffs = [100 * sum(coef * counts_by_seed[str(seed)][arm] for arm, coef in coefficients.items()) / n
             for seed in SEEDS]
    mean, sd = statistics.mean(diffs), statistics.stdev(diffs)
    result = {'differences_pp': diffs, 'mean_pp': mean, 'sample_sd_pp': sd}
    if not descriptive:
        margin = T95_DF9 * sd / math.sqrt(len(SEEDS))
        result['ci95_pp'] = [mean - margin, mean + margin]
        result['role'] = 'primary' if primary else 'pointwise_auxiliary'
        if primary:
            result['interval_decision'] = practical_decision(result['ci95_pp'])
    return result


def _analysis(counts, n, joint, *, descriptive=False):
    report = {'n': n, 'correct_by_seed': counts, 'pe2': {}}
    families = [('pe2', PE2_CONTRASTS)] + ([('pe3', PE3_CONTRASTS)] if joint else [])
    for stage, definitions in families:
        report[stage] = {name: _contrast(counts, n, coef, primary=i == 0, descriptive=descriptive)
                         for i, (name, coef) in enumerate(definitions.items())}
    return report


def _report(base, cells, overlap, audits, joint):
    excluded = set(overlap['matched_dev_ids'])
    full, without = ({str(seed): {} for seed in SEEDS} for _ in range(2))
    for job, cell in cells:
        seed, arm = str(job.seed), ARM_NAMES[job.embed, job.deep]
        full[seed][arm] = cell['correct']
        without[seed][arm] = sum(row['correct'] for row in cell['samples'] if row['id'] not in excluded)
    n = base['dev_n']
    report = _analysis(full, n, joint)
    pe2 = report['pe2']
    signed_advantage = pe2['signed_minus_magnitude']['interval_decision'] == 'practical_advantage'
    baseline_advantage = pe2['signed_minus_binary']['ci95_pp'][0] > DELTA_PP
    exposure = {family: ('passed' if passed is True else
                         'insufficient_control' if passed is False else 'not_recorded')
                for family, passed in audits.items()}
    interpretation = {
        'exposure_audit': exposure,
        'pe2_signed_over_magnitude_claim_supported': signed_advantage and audits['pe2'] is True,
        'pe2_advantage_over_both_comparators_with_exposure': (signed_advantage and baseline_advantage
                                                             and audits['pe2'] is True),
    }
    if joint:
        interpretation['pe3_position_decision'] = (
            report['pe3']['embed_only_minus_deep_only']['interval_decision'] if audits['pe3'] is True
            else 'not_interpretable_without_passing_exposure')
    return {**base, 'status': 'complete', 'complete_cells': len(cells), 'seeds': list(SEEDS),
            'delta_pp': DELTA_PP, 't_df': len(SEEDS) - 1,
            'interval_scope': 'fixed holdout; seed variation, not independent sample-level repeats',
            'shared_evidence': joint, 'overlap': overlap, 'results': report,
            'without_overlap_descriptive': _analysis(without, n - len(excluded), joint, descriptive=True),
            'interpretation': interpretation}


def run(args, stop):
    directory = args.directory.resolve(strict=True)
    # Use the same writer lock as formal training; hold through validation and evaluation.
    with single_writer(directory):
        plan, plan_digest, jobs, checksums, audits_pass, audits = _read_formal(directory)
        device = configure_device(args.device)
        environment = recorded_environment(device)
        if digest_object(plan.get('environment')) != digest_object(environment):
            raise ValueError('Evaluation environment differs from the frozen formal environment')
        identities = {cell_config(job): digest_object({'plan': plan_digest, 'cell': asdict(job)})
                      for job in jobs}
        for name, identity in identities.items():
            if stop.requested:
                return {'status': 'paused_before_holdout'}
            _verified_checkpoint(directory / name, identity, checksums[name])
        if stop.requested:
            return {'status': 'paused_before_holdout'}
        data = prepare(args.train, stage='formal')
        if data.fingerprint != plan.get('data_fingerprint'):
            raise ValueError('Prepared data fingerprint differs from the frozen formal plan')
        training_texts = _training_texts(args.train, data.train.ids.tolist())
        if stop.requested:
            return {'status': 'paused_before_holdout'}

        output = directory / 'holdout'
        spec = {'version': 1, 'plan_digest': plan_digest, 'checkpoint_sha256': checksums,
                'archive_sha256': SOURCE_SHA256, 'archive_source': SOURCE, 'member': DEV_MEMBER,
                'audits_pass': audits_pass, 'audit_pass_by_family': audits}
        run_digest = freeze(output / 'run.json', spec)
        if stop.requested:
            return {'status': 'paused_before_holdout'}
        raw = _open_dev(args.archive)
        dev_sha = hashlib.sha256(raw).hexdigest()
        split, overlap = _encode_dev(raw, data.vocab, jobs[0].max_len, training_texts)
        ids, labels = split.ids.tolist(), split.labels.tolist()
        base = {'run_digest': run_digest, 'plan_digest': plan_digest, 'archive_source': SOURCE,
                'archive_sha256': SOURCE_SHA256, 'member': DEV_MEMBER, 'dev_sha256': dev_sha,
                'dev_n': len(ids), 'dev_label_counts': {str(y): labels.count(y) for y in (0, 1)},
                'audits_pass': audits_pass, 'audit_pass_by_family': audits}
        cells = []
        for job in jobs:
            if stop.requested:
                break
            name = cell_config(job)
            cell_path = output / name / 'predictions.json'
            identity, sha = identities[name], checksums[name]
            metadata = {'run_digest': run_digest, 'dev_sha256': dev_sha, 'identity': identity,
                        'checkpoint_sha256': sha, 'job': asdict(job)}
            if cell_path.exists():
                cell = _resume_cell(cell_path, metadata, ids, labels)
            else:
                checkpoint = _verified_checkpoint(directory / name, identity, sha)
                model = best_model(job, data, checkpoint, device)
                del checkpoint
                predictions = _predictions(model, split, job.batch_size, device, stop)
                del model
                if predictions is None:
                    break
                cell = _cell_result(metadata, ids, labels, predictions)
                atomic_json(cell_path, cell)
            cells.append((job, cell))
        if len(cells) == len(jobs):
            result = _report(base, cells, overlap, audits, len(jobs) == 50)
        else:
            result = {**base, 'status': 'paused', 'complete_cells': len(cells)}
        atomic_json(output / 'summary.json', result)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True, help='Completed formal run directory')
    parser.add_argument('--train', type=Path, required=True, help='Original official train.tsv')
    parser.add_argument('--archive', type=Path, required=True, help='Original official SST-2.zip')
    parser.add_argument('--device', default='cuda', help='Must match the frozen formal device')
    args = parser.parse_args(argv)
    with stop_signals() as stop:
        result = run(args, stop)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
