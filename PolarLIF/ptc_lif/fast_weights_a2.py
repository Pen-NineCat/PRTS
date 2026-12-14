"""Frozen A2 experiment and artifact-only verification CLI (no SHD or training)."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback

# Control NumPy BLAS before importing NumPy when invoked as a module.
if __name__ == '__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np
import torch

from . import fast_weights_a2_data as data
from . import fast_weights_a2_stats as stats
from .fast_weights_a2_audit import audit
from .fast_weights_a2_core import group_metrics, probe, replay


REPO = Path(__file__).resolve().parents[1]
PLAN = Path('Docs/Plans/A2_实验方案.md')
CONFIG = Path('Docs/Plans/A2_frozen.json')
DEFAULT_ROOT = REPO / 'results/fast-weights-a2/v1'
PROTOCOL_SOURCES = (
    'ptc_lif/fast_weights_a2.py', 'ptc_lif/fast_weights_a2_data.py', 'ptc_lif/fast_weights_a2_core.py',
    'ptc_lif/fast_weights_a2_stats.py', 'ptc_lif/fast_weights_a2_audit.py', 'ptc_lif/fast_weights.py',
    'ptc_lif/fast_weights_batch.py', 'uv.lock', 'pyproject.toml', '.python-version',
    'tests/test_fast_weights_a2_core.py', 'tests/test_fast_weights_a2_data.py',
)


def digest_file(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest_stream(handle)


def _digest_stream(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1048576), b''):
        digest.update(block)
    return digest.hexdigest()


def _json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n',
                    encoding='utf-8')


def _load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def binding():
    cfg = _load(REPO / CONFIG)
    if digest_file(REPO / PLAN) != cfg['plan_sha256']:
        raise ValueError('The A2 plan does not match its frozen SHA-256')
    values = {str(path).replace('\\', '/'): digest_file(REPO / path) for path in (PLAN, CONFIG, *PROTOCOL_SOURCES)}
    return cfg, values


def runtime_environment(hashes):
    try:
        git = subprocess.run(['git', 'rev-parse', '--verify', 'HEAD'], cwd=REPO, check=False,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout.strip()
    except FileNotFoundError:
        git = ''
    return {'source_sha256': hashes, 'git_head': git or None, 'python': sys.version,
            'python_executable': sys.executable, 'numpy': np.__version__, 'torch': str(torch.__version__),
            'platform': platform.platform(), 'machine': platform.machine(), 'processor': platform.processor(),
            'device': 'cpu', 'dtype': 'float64', 'torch_threads': torch.get_num_threads(),
            'torch_interop_threads': torch.get_num_interop_threads(),
            'openblas_num_threads': os.environ.get('OPENBLAS_NUM_THREADS'),
            'cwd': str(Path.cwd()), 'command_argv': [sys.executable, '-m', 'ptc_lif.fast_weights_a2', *sys.argv[1:]]}


def peak_memory():
    if os.name == 'nt':
        import ctypes as ct
        from ctypes import wintypes as wt

        class ProcessMemory(ct.Structure):
            _fields_ = [('cb', wt.DWORD), ('PageFaultCount', wt.DWORD), *[(name, ct.c_size_t) for name in (
                'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage',
                'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]]

        counters = ProcessMemory()
        counters.cb = ct.sizeof(counters)
        kernel = ct.WinDLL('kernel32', use_last_error=True)
        psapi = ct.WinDLL('psapi', use_last_error=True)
        kernel.GetCurrentProcess.restype = wt.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = (wt.HANDLE, ct.POINTER(ProcessMemory), wt.DWORD)
        psapi.GetProcessMemoryInfo.restype = wt.BOOL
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ct.byref(counters), counters.cb):
            raise ct.WinError(ct.get_last_error())
        return int(counters.PeakWorkingSetSize)
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == 'darwin' else 1024 * peak)


class Run:
    def __init__(self, directory, limits):
        self.path, self.limits = directory, limits
        self.start = time.perf_counter()
        self.peak = 0
        self.bytes = 0
        self.arrays = {}
        self.events = []
        self.path.mkdir(parents=True, exist_ok=False)

    def log(self, event, **payload):
        elapsed = time.perf_counter() - self.start
        row = {'event': event, 'utc': datetime.now(timezone.utc).isoformat(), 'wall_seconds': elapsed, **payload}
        with (self.path / 'run.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        self.events.append(row)
        print(f'{elapsed:7.2f}s {event}', flush=True)

    def guard(self):
        self.peak = max(self.peak, peak_memory())
        if (self.peak > self.limits['budget_memory_bytes'] or self.bytes > self.limits['budget_disk_bytes']
                or time.perf_counter() - self.start > self.limits['budget_seconds']):
            raise RuntimeError(f'A2 resource budget exceeded, stopping without changing matrix: {self.peak=}, {self.bytes=}')

    def save(self, name, arrays):
        path = self.path / name
        canonical = {key: np.ascontiguousarray(np.asarray(val, dtype=val.dtype.newbyteorder('<')))
                     for key, val in sorted(arrays.items())}
        self.arrays[name] = _array_meta(canonical)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **canonical)
        self.bytes += path.stat().st_size
        self.guard()

    def finalize(self, mode):
        self.guard()
        files = [p for p in self.path.rglob('*') if p.is_file()]
        _json(self.path / 'resources.json', {'mode': mode, 'wall_seconds': time.perf_counter() - self.start,
              'peak_working_set_bytes': self.peak, 'bytes_before_manifest': sum(p.stat().st_size for p in files),
              'peak_memory_method': 'Windows PeakWorkingSetSize' if os.name == 'nt' else 'getrusage max RSS'})
        self.log('complete', mode=mode, peak_memory_bytes=self.peak)
        manifest = {'format': 'A2-v1', 'mode': mode, 'files_sha256': {
            p.relative_to(self.path).as_posix(): digest_file(p) for p in self.path.rglob('*') if p.is_file()},
            'arrays': self.arrays}
        _json(self.path / 'manifest.json', manifest)


def _array_meta(arrays):
    return {k: {'dtype': a.dtype.str, 'shape': list(a.shape),
                'sha256_c_order': hashlib.sha256(a.tobytes(order='C')).hexdigest()} for k, a in arrays.items()}


def read_bundle(path):
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def _input(a, geometry, order):
    return a[f'keys_{geometry}'], a[f'ids_{order}'], a[f'labels_{order}'], a['target']


def _slice(a, indices):
    return {k: v if k in ('logical_id', 'group', 'pair_id') else v[indices] for k, v in a.items()}


def _unique_cells(configs):
    seen = set()
    for config in configs:
        for cell in stats.CELLS:
            uid = stats.cell_id(config, cell)
            if uid not in seen:
                seen.add(uid)
                encoding, rule = cell.split('_')
                yield uid, config[1], config[2], encoding, rule, 1.0 if rule == 'add' else config[3]


def experiment(cfg, run, smoke):
    configs = [tuple(c) for c in cfg['configs']]
    gen, rt = cfg['generator'], cfg['runtime']
    count = gen['smoke_per_load'] if smoke else gen['episodes_per_load']
    seed = gen['smoke_seed'] if smoke else gen['formal_seed']
    artifacts, geometry_summary, probe_summary, audits, input_bindings, probe_max = {}, {}, {}, {}, {}, {}
    for n in sorted({c[0] for c in configs}):
        arrays = data.generate(n, range(count), seed, gen['max_pair_attempts'])
        data.validate(arrays, n)
        cells = list(_unique_cells(c for c in configs if c[0] == n))
        if len({v[0] for v in cells}) != len(cells):
            raise ValueError('Duplicate physical replay cell')
        ranges = [slice(i, min(i + rt['batch'], count)) for i in range(0, count, rt['batch'])]
        run.log(f'N={n} generated', episodes=count, physical_cells=len(cells))
        if not smoke:
            run.save(f'episodes/n{n}.npz', arrays)
        geometry_artifacts = {}
        for geometry in data.GEOMETRIES:
            for encoding in data.ENCODINGS:
                parts = [data.geometry(data.gram8(arrays[f'keys_{geometry}'][sl], encoding), geometry, encoding,
                                       arrays['same'][sl]) for sl in ranges]
                name = f'{geometry}/{encoding}'
                geometry_artifacts[name] = {'episode_id': arrays['id'], **{
                    k: np.concatenate([part[k] for part in parts]) for k in parts[0]}}
                if not smoke:
                    run.save(f'geometry/n{n}-{geometry}-{encoding}.npz', geometry_artifacts[name])
        geom_summary = stats.summarize_geometry(geometry_artifacts, n)
        if not smoke:
            geometry_summary[str(n)] = geom_summary
        audit_ids = {}
        for uid, geometry, _, encoding, _, _ in cells:
            if smoke:
                continue
            h = geom_summary[f'{geometry}/{encoding}']['first_collision_h']
            audit_ids[uid] = np.array(sorted(set(cfg['audit_episodes']) | ({h} if h is not None else set())))
        for key in sorted({(g, o) for _, g, o, *_ in cells}):
            input_bindings[f'n{n}-{key[0]}-{key[1]}'] = {'sha256': data.input_fingerprint(*_input(arrays, *key)),
                                                          'cells': [uid for uid, g, o, *_ in cells if (g, o) == key]}
        rows, saved_scores = {v[0]: [] for v in cells}, {v[0]: [] for v in cells}
        for sl in ranges:
            batch = _slice(arrays, sl)
            batch_inputs = {(g, o): _input(batch, g, o) for _, g, o, *_ in cells}
            fingerprints = {k: data.input_fingerprint(*v) for k, v in batch_inputs.items()}
            grams, add_invariance = {}, {}
            for uid, geometry, order, encoding, rule, eta in cells:
                keys, ids, labels, target = batch_inputs[(geometry, order)]
                start = n if order == 'late' else None
                actual = final, before, after = replay(keys, ids, labels, target, start, encoding, rule, eta)
                if any(x is not None and not np.isfinite(x).all() for x in actual):
                    raise ValueError(f'Nonfinite replay: {uid}, {sl}')
                if n == 32 and rule == 'add':
                    other = add_invariance.pop((geometry, encoding), None)
                    if other is None:
                        add_invariance[(geometry, encoding)] = final
                    elif not np.allclose(final, other, atol=cfg['audit_atol'], rtol=0):
                        raise ValueError(f'Additive block swap changed recall: {uid}, {sl}')
                if start is not None:
                    if (geometry, encoding) not in grams:
                        grams[geometry, encoding] = data.gram8(keys, encoding)
                    buckets, totals, maxima = probe(keys, ids, labels, target, start, encoding, rule, eta,
                                                    grams[geometry, encoding], batch['same'], before, after)
                    info = probe_max.setdefault(uid, {})
                    for k, v in maxima.items():
                        info[k] = max(info.get(k, 0.0), v)
                if not smoke:
                    metrics = group_metrics(final, target, batch['initial'], before)
                    record = {'episode_id': batch['id'], **metrics}
                    if start is not None:
                        record.update(probe_counts=buckets, probe_sums=totals)
                    rows[uid].append(record)
                    wanted = np.isin(batch['id'], audit_ids[uid])
                    if wanted.any():
                        scores = {'episode_id': batch['id'][wanted], 'final': final[wanted]}
                        if start is not None:
                            scores.update(before=before[wanted], after=after[wanted], write_id=ids[wanted, start],
                                          write_value=np.eye(16, dtype='<f8')[labels[wanted, start]])
                        saved_scores[uid].append(scores)
                if data.input_fingerprint(*batch_inputs[(geometry, order)]) != fingerprints[(geometry, order)]:
                    raise ValueError(f'Replay modified shared inputs in {uid}')
                run.guard()
            if add_invariance:
                raise ValueError('Missing additive block-swap control')
        if not smoke:
            for uid, geometry, order, encoding, rule, eta in cells:
                record = artifacts[uid] = concat(rows[uid])
                sampled = concat(saved_scores[uid])
                wanted = audit_ids[uid]
                if not np.array_equal(sampled['episode_id'], wanted):
                    raise ValueError(f'Incomplete audit set: {uid}')
                audits[uid] = run_audit(arrays, record, sampled, geometry, order, encoding, rule, eta)
                check_audit_geometry(audits[uid], geometry_artifacts[f'{geometry}/{encoding}'])
                run.save(f'cells/{uid}.npz', record)
                run.save(f'audit/{uid}.npz', sampled)
                if order == 'late':
                    probe_summary[uid] = stats.summarize_probe(record, n)
        run.log(f'N={n} replays complete')
    if smoke:
        # Only engineering checks: no endpoint, comparative score, or statistical summary.
        _json(run.path / 'smoke.json', {'status': 'passed', 'episodes_per_load': count,
              'seed': seed, 'probe_formula_checks': len(probe_max), 'unique_cells': sum(len(x['cells']) for x in input_bindings.values())})
        return
    summary = stats.statistical_summary(cfg, artifacts, run.guard)
    summary.update(geometry=geometry_summary, probe=probe_summary, input_bindings=input_bindings)
    _json(run.path / 'summary.json', summary)
    _json(run.path / 'acceptance.json', {'ledger_audits': audits, 'probe_max_absolute_errors': probe_max,
                                       'logical_cell_count': len(configs) * len(stats.CELLS),
                                       'physical_cell_count': len(artifacts)})
    run.log('statistics complete')


def concat(rows):
    return {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}


def run_audit(arrays, record, sample, geometry, order, encoding, rule, eta):
    h = sample['episode_id']
    inputs = _slice(arrays, h)
    keys, ids, labels, target = _input(inputs, geometry, order)
    n = keys.shape[1]
    start = n if order == 'late' else None
    metrics = {k: v[h] for k, v in record.items() if k not in ('episode_id', 'probe_counts', 'probe_sums')}
    if start is not None and (not np.array_equal(sample['write_id'], ids[:, start]) or not np.array_equal(
            sample['write_value'], np.eye(16)[labels[:, start]])):
        raise ValueError('Saved probe event differs from the first actual R1 write')
    return audit(keys, ids, labels, target, inputs['initial'], start, encoding, rule, eta,
                 (sample['final'], sample.get('before'), sample.get('after')), metrics,
                 episode_ids=h, expected_gram=data.gram8(keys, encoding))


def check_audit_geometry(audited, geometry_record):
    h = audited['episodes']
    signed = geometry_record['all_signed'][h]
    if signed[:, -1].tolist() != audited['collision_pairs'] or signed[:, 0].tolist() != audited['antipodal_pairs']:
        raise ValueError(f'Audited collision counts differ from the geometry histogram: {h}')


def integrity(path, mode):
    manifest = _load(path / 'manifest.json')
    if manifest['format'] != 'A2-v1' or manifest['mode'] != mode:
        raise ValueError(f'Unexpected manifest format/mode: {path}')
    existing = {p.relative_to(path).as_posix() for p in path.rglob('*') if p.is_file()} - {'manifest.json'}
    if existing != manifest['files_sha256'].keys():
        raise ValueError(f'Unexpected missing or added artifacts in {path}')
    for name, sha in manifest['files_sha256'].items():
        if digest_file(path / name) != sha:
            raise ValueError(f'Artifact file hash mismatch: {name}')
    for name, meta in manifest['arrays'].items():
        if _array_meta(read_bundle(path / name)) != meta:
            raise ValueError(f'Array content mismatch: {name}')
    return manifest


def close_tree(a, b, name='summary', tol=1e-10):
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for key in a:
            close_tree(a[key], b[key], f'{name}/{key}', tol)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            close_tree(x, y, f'{name}/{i}', tol)
    elif isinstance(a, float) and isinstance(b, float):
        if not math.isclose(a, b, rel_tol=0, abs_tol=tol):
            raise ValueError(f'Summary mismatch {name}: {a} != {b}')
    elif type(a) is not type(b) or a != b:
        raise ValueError(f'Summary mismatch {name}: {a} != {b}')


def verify(path, cfg):
    started = time.perf_counter()
    integrity(path, 'formal')
    if _load(path / 'config.json') != cfg:
        raise ValueError('Stored frozen config differs')
    result = _load(path / 'summary.json')
    acceptance = _load(path / 'acceptance.json')
    artifacts, geom, probes, fingerprints = {}, {}, {}, {}
    configs = list(map(tuple, cfg['configs']))
    for n in sorted({c[0] for c in configs}):
        arrays = read_bundle(path / f'episodes/n{n}.npz')
        data.validate(arrays, n)
        if not np.array_equal(arrays['id'], np.arange(cfg['generator']['episodes_per_load'])):
            raise ValueError(f'Missing raw episodes for N={n}')
        geoms = {f'{g}/{e}': read_bundle(path / f'geometry/n{n}-{g}-{e}.npz')
                 for g in data.GEOMETRIES for e in data.ENCODINGS}
        for name, rec in geoms.items():
            if not np.array_equal(rec['episode_id'], arrays['id']):
                raise ValueError(f'Missing geometry episode in {name}')
        geom[str(n)] = stats.summarize_geometry(geoms, n)
        cells = list(_unique_cells(c for c in configs if c[0] == n))
        for g, o in sorted({(g, o) for _, g, o, *_ in cells}):
            fingerprints[f'n{n}-{g}-{o}'] = {'sha256': data.input_fingerprint(*_input(arrays, g, o)),
                                             'cells': [uid for uid, gg, oo, *_ in cells if (g, o) == (gg, oo)]}
        for uid, g, o, e, r, eta in cells:
            record = artifacts[uid] = read_bundle(path / f'cells/{uid}.npz')
            sample = read_bundle(path / f'audit/{uid}.npz')
            first = geom[str(n)][f'{g}/{e}']['first_collision_h']
            expected = sorted(set(cfg['audit_episodes']) | ({first} if first is not None else set()))
            if sample['episode_id'].tolist() != expected:
                raise ValueError(f'Wrong audited episodes: {uid}')
            audited = run_audit(arrays, record, sample, g, o, e, r, eta)
            check_audit_geometry(audited, geoms[f'{g}/{e}'])
            close_tree(audited, acceptance['ledger_audits'][uid], uid)
            if o == 'late':
                probes[uid] = {}
                for i, bucket in enumerate(stats.BUCKETS):
                    count = sum(map(int, record['probe_counts'][:, i]))
                    sums = {metric: math.fsum(record['probe_sums'][:, i, j])
                            for j, metric in enumerate(stats.PROBE_METRICS)}
                    probes[uid][bucket] = {'n': count, 'sum': sums,
                                          'mean': {k: v / count for k, v in sums.items()} if count else None}
    rebuilt = stats.statistical_summary(cfg, artifacts, independent=True)
    rebuilt.update(geometry=geom, probe=probes, input_bindings=fingerprints)
    close_tree(rebuilt, result)
    print(f'Independent ledger and artifact-only summary verified ({len(artifacts)} physical cells) '
          f'in {time.perf_counter() - started:.2f}s; peak working set {peak_memory()} bytes.', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    actions = parser.add_subparsers(dest='mode', required=True)
    for action in ('smoke', 'run', 'verify'):
        sub = actions.add_parser(action)
        sub.add_argument('--run-id', required=True)
        if action == 'run':
            sub.add_argument('--smoke-id', required=True)
    compare = actions.add_parser('compare')
    compare.add_argument('first')
    compare.add_argument('second')
    args = parser.parse_args(argv)
    ids = ((args.first, args.second) if args.mode == 'compare' else (args.run_id,))
    if args.mode == 'run':
        ids += (args.smoke_id,)
    if any(not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,63}', x) for x in ids):
        parser.error('run IDs must be short lowercase letters/digits/hyphens')
    if args.mode == 'compare':
        a, b = (args.root / x for x in ids)
        if a.resolve() == b.resolve():
            parser.error('compare requires two distinct run directories')
        ma, mb = integrity(a, 'formal'), integrity(b, 'formal')
        env_a, env_b = (_load(p / 'environment.json') for p in (a, b))
        for field in set(env_a) - {'command_argv', 'cwd'}:
            if env_a[field] != env_b[field]:
                raise ValueError(f'Rerun environment differs: {field}')
        if ma['arrays'] != mb['arrays'] or any((a / f).read_bytes() != (b / f).read_bytes()
                                               for f in ('summary.json', 'acceptance.json')):
            raise ValueError('Same-environment replication mismatch')
        print(f'Identical content for {len(ma["arrays"])} array bundles, summary and acceptance records.', flush=True)
        return
    cfg, hashes = binding()
    torch.set_num_threads(cfg['runtime']['torch_threads'])
    torch.set_num_interop_threads(1)
    path = args.root / args.run_id
    if args.mode == 'verify':
        with torch.inference_mode():
            verify(path, cfg)
        return
    mode = 'smoke' if args.mode == 'smoke' else 'formal'
    if mode == 'formal':
        parent = args.root / args.smoke_id
        integrity(parent, 'smoke')
        if _load(parent / 'environment.json')['source_sha256'] != hashes or _load(parent / 'smoke.json')['status'] != 'passed':
            raise ValueError('A successful unscored smoke run with the current frozen implementation is required')
    run = Run(path, cfg['runtime'])
    try:
        run.log('start', mode=mode)
        if shutil.disk_usage(path).free < cfg['runtime']['budget_disk_bytes']:
            raise RuntimeError('Less than the frozen 1 GiB disk budget remains free')
        shutil.copyfile(REPO / CONFIG, path / 'config.json')
        env = runtime_environment(hashes)
        if mode == 'formal':
            env['smoke_id'] = args.smoke_id
        _json(path / 'environment.json', env)
        with torch.inference_mode():
            experiment(cfg, run, mode == 'smoke')
        if binding()[1] != hashes:
            raise RuntimeError('A bound source file changed during execution')
        run.finalize(mode)
    except (Exception, KeyboardInterrupt) as failure:
        run.log('interrupted' if isinstance(failure, KeyboardInterrupt) else 'failed',
                error=repr(failure), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
