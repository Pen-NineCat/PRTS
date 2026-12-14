"""Prepare or verify PE8F encoded training inputs only; never import the optimizer runner entry."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import torch

from .data import OFFICIAL_TRAIN_SHA256
from .new_domain_panel import AMAZON
from .pilot import PROJECT, ROOT, TRACK_FILES, digest_object, file_hashes, freeze
from .runner import atomic_file, read_json, single_writer, stop_signals
from .source_domain_formal_data import freeze_formal_sources, prepare_formal_sources, thaw_formal_sources

STAGE = 'pe8-formal-inputs'
PILOT = '46aa041af2978fcde6c0fd427ebb66a5b64629d55f981aa3d3c4e0423ea5a5ea'
DOMAINS = ('sst2', 'amazon')
RAW = dict(sst2=OFFICIAL_TRAIN_SHA256, amazon=AMAZON['sha256'])
FILES = tuple(dict.fromkeys((*TRACK_FILES, 'PolarEncoder/Docs/Plans/PE8F_完整训练冻结方案.md',
                             *(f'PolarEncoder/polarenc/{m}.py' for m in ('source_domain_prepare',
                               'source_domain_formal_data', 'source_domain_data', 'new_domain_panel', 'yelp_panel')))))


def _never_stop():
    return False


def _sha_file(path, stopped):
    h = hashlib.sha256()
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError('Expected a regular, nonredirected artifact')
    with path.open('rb') as stream:
        while not stopped():
            chunk = stream.read(1024 * 1024)
            if not chunk:
                return h.hexdigest()
            h.update(chunk)
    return None


def _records(sources):
    if set(sources) != set(DOMAINS) or sources['sst2'].vocab != sources['amazon'].vocab:
        raise ValueError('The prepared domains must share exactly one vocabulary')
    vocab = sources['sst2'].vocab
    return dict(vocab_size=len(vocab), vocab_sha256=digest_object(sorted(vocab.items(), key=lambda kv: kv[1])),
                fingerprints={d: sources[d].fingerprint for d in DOMAINS},
                training_splits={d: sources[d].metadata for d in DOMAINS})


def load_prepared(directory, expected_digest=None, *, stopped=_never_stop):
    """Read only the pinned inputs; return ``(sources, plan, digest)`` or None on stop."""
    directory = Path(directory).resolve(strict=True)
    path, cache = directory / 'plan.json', directory / 'encoded-inputs.pt'
    if path.resolve(strict=True) != path:
        raise ValueError('Prepared manifest must not redirect')
    plan = read_json(path)
    digest = digest_object(plan)
    if (plan['stage'] != STAGE or plan['version'] != 1 or plan['raw_input_sha256'] != RAW
            or plan['parents'] != dict(pilot_plan_digest=PILOT)
            or (expected_digest is not None and digest != expected_digest)
            or plan['files'] != file_hashes(FILES)):
        raise ValueError('Prepared inputs do not match the frozen PE8F procedure/version')
    calculated = _sha_file(cache, stopped)
    if calculated is None:
        return None
    if not isinstance(plan['encoded_cache_sha256'], str) or not re.fullmatch('[0-9a-f]{64}', plan['encoded_cache_sha256']) \
            or calculated != plan['encoded_cache_sha256']:
        raise ValueError('Prepared training cache SHA-256 mismatch')
    data = thaw_formal_sources(torch.load(cache, map_location='cpu', weights_only=True))
    if any(plan[k] != v for k, v in _records(data).items()):
        raise ValueError('Prepared source fingerprints, vocabulary or metadata disagree')
    return None if stopped() else (data, plan, digest)


def prepare_inputs(directory, pilot, sst2, amazon, *, stopped=_never_stop):
    pilot, directory = Path(pilot).resolve(strict=True), Path(directory).resolve()
    for source in (pilot, Path(sst2).resolve(strict=True), Path(amazon).resolve(strict=True)):
        if directory.is_relative_to(source) or source.is_relative_to(directory):
            raise ValueError('Preparation output must be separate from all raw and pilot inputs')
    with single_writer(directory):
        if (directory / 'plan.json').exists():
            loaded = load_prepared(directory, stopped=stopped)
            return {'status':'paused_preparing'} if loaded is None else {'status':'prepared', 'prepared_digest':loaded[2]}
        if any(p.name not in {'.writer.lock','encoded-inputs.pt'} or p.is_symlink() for p in directory.iterdir()):
            raise ValueError('Choose a new PE8F input preparation directory')
        pilot_manifest, pilot_result = (read_json(pilot / name) for name in ('plan.json', 'summary.json'))
        if (digest_object(pilot_manifest) != PILOT or pilot_result['plan_digest'] != PILOT
                or pilot_result['status'] != 'pilot_complete' or pilot_result['completed_cells'] != 4
                or any(pilot_result['exposure_screen'].values())
                or any(_sha_file(ROOT / k, stopped) != v for k, v in pilot_manifest['files'].items())):
            if stopped():
                return {'status':'paused_preparing'}
            raise ValueError('The original passing PE8 pilot and its frozen files are required')
        sources = prepare_formal_sources(sst2, amazon, stopped=stopped)
        if sources is None or stopped():
            return {'status':'paused_preparing'}
        cache = directory/'encoded-inputs.pt'
        if cache.resolve() != cache:
            raise ValueError('Prepared output cache must not redirect')
        atomic_file(cache, lambda f: torch.save(freeze_formal_sources(sources), f))
        sha = _sha_file(cache, stopped)
        if sha is None:
            return {'status':'paused_preparing'}
        spec = dict(stage=STAGE, version=1, files=file_hashes(FILES), raw_input_sha256=RAW,
                    encoded_cache_sha256=sha, parents=dict(pilot_plan_digest=PILOT), **_records(sources))
        pin = freeze(directory/'plan.json', spec)
        return {'status':'prepared','prepared_digest':pin}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key, relative in (('directory','results/pe8-formal-inputs-v1'),('pilot','results/pe8-source-pilot-v1'),
                          ('sst2','data/SST-2/train.tsv'),('amazon','data/pe7/amazon_review_polarity_csv.tgz')):
        parser.add_argument('--'+key, type=Path, default=PROJECT/relative)
    opt=parser.parse_args(argv)
    with stop_signals() as stop:
        out=prepare_inputs(opt.directory,opt.pilot,opt.sst2,opt.amazon,stopped=lambda:stop.requested)
    print(json.dumps(out,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
