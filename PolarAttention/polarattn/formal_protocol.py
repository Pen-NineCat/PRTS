"""PA2 formal matrix, training-side bindings, and benchmark commitments (no evaluation I/O)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path

import torch
from polarenc import runner
from polarenc.data import MAX_VOCAB_SIZE, OFFICIAL_TRAIN_SHA256, prepare

from . import analysis, pilot_protocol, pilot_review, pilot_timing
from .fixtures import ARMS, arm_id
from .model import PAClassifier
from .pilot_protocol import data_binding, digest, file_sha256

VERSION = 'pa2-sst2-fp32-v1'
SEEDS = tuple(range(10))
REGULARIZER = 0.50
FORMAL_SECONDS = 96 * 60 * 60
CHECKPOINT_EVERY = 128
TRAIN_ENDORSEMENT = 'PA2 training only; lambda=.50'

_REPO = Path(__file__).resolve().parents[2]
_PREREGISTRATION = 'PolarAttention/Docs/Plans/PA2_正式预注册.md'
_SOURCES = (
    'PolarAttention/polarattn/__init__.py',
    'PolarAttention/polarattn/analysis.py',
    'PolarAttention/polarattn/attention.py',
    'PolarAttention/polarattn/auditing.py',
    'PolarAttention/polarattn/fixtures.py',
    'PolarAttention/polarattn/formal.py',
    'PolarAttention/polarattn/formal_audit.py',
    'PolarAttention/polarattn/formal_protocol.py',
    'PolarAttention/polarattn/formal_state.py',
    'PolarAttention/polarattn/model.py',
    'PolarAttention/polarattn/pilot_gate.py',
    'PolarAttention/polarattn/pilot_protocol.py',
    'PolarAttention/polarattn/pilot_review.py',
    'PolarAttention/polarattn/pilot_timing.py',
    'PolarEncoder/polarenc/__init__.py',
    'PolarEncoder/polarenc/data.py',
    'PolarEncoder/polarenc/model.py',
    'PolarEncoder/polarenc/runner.py',
    _PREREGISTRATION,
)
_ENVIRONMENT = ('.python-version', 'pyproject.toml', 'uv.lock')
# Recorded in PE2/PE3 SST-2 Results §1. Never derive this commitment from a
# local dev member, an archive, or old predictions at PA2 preparation time.
_DEV_SHA256 = '54a9c12c77e402fc14d6a66a506f24d999f596b0176eb777c972cccc2f9cc4b0'
_STABLE_TENSORS = ('ids', 'mask', 'labels')
_QK_PREFIXES = ('block.attn.q_quantizer.', 'block.attn.k_quantizer.')


@dataclass(frozen=True, slots=True)
class FormalJob:
    """A fixed PA2 job implementing the PE runner's fitting interface."""

    seed: int
    qk_mode: str
    mapping: str
    regularizer: float = field(default=REGULARIZER, init=False)
    epochs: int = field(default=6, init=False)
    steps: int = field(default=4, init=False)
    width: int = field(default=128, init=False)
    heads: int = field(default=4, init=False)
    max_len: int = field(default=64, init=False)
    ff_width: int = field(default=256, init=False)
    batch_size: int = field(default=64, init=False)

    def __post_init__(self):
        if type(self.seed) is not int or self.seed not in SEEDS:
            raise ValueError('PA2 job must use a frozen formal seed (0–9)')
        if type(self.qk_mode) is not str or type(self.mapping) is not str:
            raise ValueError('PA2 job requires a physical arm')
        arm_id(self.qk_mode, self.mapping)

    def model(self, vocab_size: int) -> PAClassifier:
        if torch.get_default_dtype() != torch.float32:
            raise ValueError('PA2 requires FP32 model construction')
        with torch.device('cpu'):
            return PAClassifier(vocab_size, qk_mode=self.qk_mode, mapping=self.mapping, steps=self.steps,
                                width=self.width, heads=self.heads, max_len=self.max_len, ff_width=self.ff_width)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _positive_seconds(value, *, cap=FORMAL_SECONDS):
    return type(value) in (int, float) and 0 < value <= cap


def _sha256(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def runtime_binding(device: torch.device) -> dict:
    """Bind formal preparation, training, and verify code plus the root environment."""
    return {'protocol': VERSION, 'device': runner.device_record(torch.device(device)),
            'source_sha256': {relative: file_sha256(_REPO / relative) for relative in _SOURCES},
            'environment_sha256': {relative: file_sha256(_REPO / relative) for relative in _ENVIRONMENT}}


def fitting_data(train_tsv: Path):
    """Load only PE's exact original training member, prepared with the full fitting split."""
    train_tsv = Path(train_tsv)
    _require(train_tsv.name == 'train.tsv', 'PA2 takes only the original official train.tsv')
    data = prepare(train_tsv, stage='formal')
    _require(data.metadata['source']['raw_sha256'] == OFFICIAL_TRAIN_SHA256,
             'PA2 requires the original official train.tsv bytes')
    return data


def _stable_split(fit, split):
    return {name: fit['tensors'][split][name] for name in _STABLE_TENSORS}


def _pilot_fit(fit):
    meta = fit['metadata']
    source_sha = meta['source']['raw_sha256']
    valid = _stable_split(fit, 'valid')
    calibration = _stable_split(fit, 'calibration')
    _require(meta['stage'] == 'pilot' and source_sha == OFFICIAL_TRAIN_SHA256
             and _sha256(fit['dataset_sha256']) and _sha256(fit['vocab_sha256'])
             and all(_sha256(t['sha256']) for split in (valid, calibration) for t in split.values()),
             'PA1 provenance is not bound to the official pilot fitting source and splits')
    _require(fit['formal_train_rows_for_cost_only'] == meta['internal_train']['rows'],
             'PA1 formal training row commitment disagrees with fitting metadata')
    return {'source_sha256': source_sha, 'dataset_sha256': fit['dataset_sha256'],
            'vocab_sha256': fit['vocab_sha256'], 'vocab_size': fit['vocab_size'],
            'formal_train_rows': meta['internal_train']['rows'], 'valid_n': valid['ids']['shape'][0],
            'majority_correct': max(fit['tensors']['valid']['class_counts']),
            'valid': valid, 'calibration': calibration}


def _projection(timing, pilot_fit, device):
    """Recompute PA1's signed projection from timing samples without running the probe."""
    profile = timing['profile']
    estimate = profile.get('estimate')
    _require(timing['pilot_eligible'] is True
             and timing['limits_seconds'] == {'timing': pilot_protocol.TIMING_SECONDS,
                                               'pilot': pilot_protocol.PILOT_SECONDS,
                                               'formal_forecast': FORMAL_SECONDS}
             and _positive_seconds(timing['elapsed_seconds'], cap=pilot_protocol.TIMING_SECONDS)
             and profile['status'] == 'complete' and profile['timing_within_budget'] is True
             and profile['device'] == str(device) and profile['checkpoint_every'] == pilot_protocol.CHECKPOINT_EVERY
             and isinstance(estimate, dict), 'PA2 requires a complete eligible PA1 timing record')
    forecast = estimate.get('formal_estimated_seconds')
    _require(_positive_seconds(forecast) and estimate['formal_within_budget'] is True
             and _positive_seconds(estimate['pilot_estimated_seconds'], cap=pilot_protocol.PILOT_SECONDS)
             and estimate['pilot_within_budget'] is True, 'PA2 forecast must be positive and within 96 hours')
    fit = timing['fit']
    pilot_rows = fit['tensors']['train']['ids']['shape'][0]
    records = profile['records']
    pilot_vocab = pilot_fit['vocab_size']
    _require(type(pilot_vocab) is int and 2 <= pilot_vocab <= MAX_VOCAB_SIZE
             and len(records) == len(ARMS)
             and all(type(record['params']) is int and record['params'] > 0 for record in records),
             'Invalid PA1 model/vocabulary projection inputs')
    width = FormalJob(SEEDS[0], *ARMS[0]).width
    scale = max(1. + (MAX_VOCAB_SIZE - pilot_vocab) * width / record['params'] for record in records)
    recomputed = pilot_timing.estimate_budget(
        records, pilot_rows=pilot_rows, valid_rows=pilot_fit['valid_n'], formal_rows=pilot_fit['formal_train_rows'],
        preparation_seconds=profile['preparation_seconds'], formal_vocab_scale=scale,
    )
    _require(estimate == recomputed, 'PA1 budget estimate disagrees with timing samples or fitting rows')
    audit_reserve = {}
    for mode, mapping in ARMS:
        arm = arm_id(mode, mapping)
        seconds = recomputed['arm_seconds'][arm]['formal']['audit_seconds']
        _require(_positive_seconds(seconds), f'Invalid PA1-derived audit reservation for {arm}')
        audit_reserve[arm] = max(5., seconds)
    return forecast, audit_reserve, {
        'kind': 'PA1 measured batches extrapolated to the PA2 model and row/epoch counts; not PA2 measurement',
        'headroom_multiplier': recomputed['headroom_multiplier'],
        'pilot_vocab_size': pilot_vocab, 'formal_vocab_cap': MAX_VOCAB_SIZE, 'formal_vocab_scale': scale,
        'formal_train_rows': recomputed['formal_rows'], 'formal_cells': recomputed['formal_cells'],
        'timing_checkpoint_every': pilot_protocol.CHECKPOINT_EVERY, 'formal_checkpoint_every': CHECKPOINT_EVERY,
        'audit_reserve_basis': 'one estimated full internal validation audit per PA2 arm/cell, minimum 5 seconds',
    }


def pilot_binding(pilot_directory: Path, timing_directory: Path, device: torch.device) -> dict:
    """Read-only PA1 reproduction; do not load the checkpoint tensors or any corpus."""
    device = torch.device(device)
    _require(device.type == 'cuda' and device.index is not None, 'PA2 admission requires the timed CUDA device')
    report = pilot_review.review(Path(pilot_directory), Path(timing_directory))
    doses = report['doses']
    finalized = len(pilot_protocol.SEEDS) * len(ARMS)
    _require(report['status'] == 'selected' and report['selected_regularizer'] == REGULARIZER
             and len(doses) == len(pilot_protocol.DOSES) == 3
             and all(d['regularizer'] == dose and type(d['cells']) is int and d['cells'] == finalized
                     and d['passed'] is (dose == REGULARIZER)
                     for d, dose in zip(doses, pilot_protocol.DOSES, strict=True)),
             'PA2 requires exactly 54 finalized PA1 cells with .50 the first passing dose')
    timing = runner.read_json(Path(timing_directory) / 'timing.json')
    timing_id = timing.pop('timing_id', None)
    _require(timing_id == report['timing_id'] == digest(timing)
             and timing['kind'] == pilot_protocol.VERSION + ':timing',
             'PA1 timing record changed after review')
    _require(timing['runtime'] == pilot_protocol.runtime_binding(device),
             'PA1 device, source or environment lock does not match this runtime')
    fit = _pilot_fit(timing['fit'])
    _require(fit['valid_n'] == report['valid_n'] and fit['majority_correct'] == report['majority_correct'],
             'PA1 validation counts disagree with signed fitting commitments')
    forecast, reserve, projection = _projection(timing, fit, device)
    return {'plan_id': report['plan_id'], 'timing_id': timing_id, 'review': report, 'runtime': timing['runtime'],
            'fit': fit, 'finalized_cells': finalized * len(doses), 'forecast_seconds': forecast,
            'audit_reserve_seconds': reserve, 'projection': projection}


def initialization_binding(vocab_size: int) -> dict:
    """Hash all 90 uncalibrated models by tensor name; preserve caller RNG streams."""
    by_seed, discrete_parameters = {}, None
    for seed in SEEDS:
        baseline, hard_only = None, None
        for mode, mapping in ARMS:
            job = FormalJob(seed, mode, mapping)
            # Match runner.train's CPU initialization without touching CUDA's RNG,
            # Python's RNG, or leaving the caller's CPU RNG advanced.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                model = job.model(vocab_size)
            common, qk = {}, {}
            for name, tensor in model.state_dict().items():
                target = qk if name.startswith(_QK_PREFIXES) else common
                target[name] = pilot_protocol._tensor_record(tensor)
            n = sum(p.numel() for p in model.parameters() if p.requires_grad)
            is_continuous = mode == 'continuous'
            if baseline is None:
                baseline, hard_only = common, qk
                if discrete_parameters is None:
                    discrete_parameters = n
            expected = discrete_parameters - (2 * job.steps * job.heads if is_continuous else 0)
            _require(common == baseline and qk == ({} if is_continuous else hard_only) and n == expected,
                     f'PA2 named initialization or parameter budget disagrees at {seed}/{mode}/{mapping}')
        by_seed[str(seed)] = {'common_sha256': digest(baseline), 'qk_sha256': digest(hard_only)}
    return {'by_seed': by_seed, 'discrete_parameters': discrete_parameters,
            'continuous_parameters': discrete_parameters - 2 * job.steps * job.heads,
            'method': 'seeded CPU FP32; exact state tensor SHA-256 by common name before cold calibration',
            'recipe': {'token_embedding_std': 1., 'position_embedding_std': .1, 'pad_row': 0,
                       'embed_deep_projection': 'normal weight std=1/sqrt(fan_in), zero bias',
                       'other_linear': 'uniform weight/bias bound=1/sqrt(fan_in)',
                       'layer_norm': 'ones weight, zero bias'}}


def _cells():
    return [{'seed': seed, 'qk_mode': mode, 'mapping': mapping, 'arm': arm_id(mode, mapping)}
            for seed in SEEDS for mode, mapping in ARMS]


def validate_plan_identity(plan: dict) -> None:
    """Verify a formal canonical digest and exactly the 10×9 ordered identities."""
    _require(isinstance(plan, dict) and plan.get('kind') == VERSION + ':formal'
             and _sha256(plan.get('plan_id')), 'Invalid PA2 plan identity')
    cells = plan.get('cells')
    expected = _cells()
    _require(isinstance(cells, list) and len(cells) == len(expected), 'PA2 plan must have exactly 90 cells')
    plan_id = plan['plan_id']
    for cell, base in zip(cells, expected, strict=True):
        _require(isinstance(cell, dict) and type(cell.get('seed')) is int
                 and cell == {**base, 'identity': digest({'plan_id': plan_id, **base})},
                 'Invalid PA2 cell identity, keys or order')
    payload = {**plan, 'cells': expected}
    del payload['plan_id']
    _require(plan_id == digest(payload), 'Invalid PA2 canonical plan digest')


def _formal_fit(data, runtime, pilot):
    """Check the formal fit against the train-side commitments from PA1."""
    _require(data.metadata['stage'] == 'formal'
             and data.metadata['source']['raw_sha256'] == OFFICIAL_TRAIN_SHA256,
             'PA2 only binds formal preparation of the official fitting source')
    _require(all(runtime[key] == pilot['runtime'][key] for key in ('device', 'environment_sha256')),
             'PA2 runtime device and environment must match PA1 timing')
    _require(_positive_seconds(pilot['forecast_seconds'])
             and set(pilot['audit_reserve_seconds']) == {arm_id(*arm) for arm in ARMS}
             and all(_positive_seconds(v) for v in pilot['audit_reserve_seconds'].values()),
             'PA2 requires a budget-eligible forecast and all per-arm audit reservations')
    fit = data_binding(data)
    train_rows = fit.pop('formal_train_rows_for_cost_only')
    fit['role'] = 'formal'
    prior = pilot['fit']
    _require(prior['source_sha256'] == data.metadata['source']['raw_sha256']
             and len(data.train.ids) == train_rows == prior['formal_train_rows']
             and len(data.valid.ids) == prior['valid_n']
             and max(fit['tensors']['valid']['class_counts']) == prior['majority_correct']
             and all(_stable_split(fit, split) == prior[split] for split in ('valid', 'calibration')),
             'PA2 fitting source, rows or stable internal splits do not match PA1')
    _require(2 <= data.vocab_size <= MAX_VOCAB_SIZE, 'Invalid PA2 formal vocabulary')
    return fit


def build_plan(data, runtime: dict, pilot: dict) -> dict:
    """Build the canonical, training-only PA2 plan without opening a benchmark file."""
    fit = _formal_fit(data, runtime, pilot)
    template = FormalJob(SEEDS[0], *ARMS[0])
    recipe = {k: v for k, v in asdict(template).items() if k not in ('seed', 'qk_mode', 'mapping')}
    recipe.update(precision='fp32', amp=False, tf32=False, deterministic=True, drop_last=False,
                  objective='cross_entropy + regularizer * rate_loss', rate_target=.20,
                  optimizer={'name': 'AdamW', 'lr': 3e-4, 'betas': [.9, .999], 'eps': 1e-8,
                             'foreach': False, 'fused': False, 'linear_embedding_weight_decay': .01,
                             'other_weight_decay': 0., 'clip_global_norm': 1.},
                  selection='maximize internal validation correct; earliest epoch wins ties',
                  early_stopping=False, cold_start=True, allow_pilot_checkpoints=False)
    n_train = len(data.train.ids)
    orders = {str(seed): [digest(data.train.ids[runner.order_for_epoch(n_train, seed, e)].tolist())
                          for e in range(template.epochs)] for seed in SEEDS}
    body = {
        'kind': VERSION + ':formal', 'fit': fit, 'runtime': runtime, 'pilot': pilot,
        'recipe': recipe, 'initialization': initialization_binding(data.vocab_size), 'orders_sha256': orders,
        'seeds': list(SEEDS), 'cells': _cells(), 'valid_n': len(data.valid.ids),
        'majority_correct': max(fit['tensors']['valid']['class_counts']),
        'expected_steps': template.epochs * ((n_train + template.batch_size - 1) // template.batch_size),
        'active_budget_seconds': FORMAL_SECONDS, 'checkpoint_every': CHECKPOINT_EVERY,
        'registry': {'benchmark': 'GLUE SST-2 public development benchmark', 'member': 'SST-2/dev.tsv',
                     'raw_sha256': _DEV_SHA256, 'n': 872, 'class_counts': [428, 444],
                     'order': 'official physical source row order', 'new_blind_holdout': False,
                     'provenance': 'PolarEncoder/Docs/Results/PE2_PE3_SST2_正式结果.md §1 (historical commitment)'},
        'inference': {'requires_complete_training_and_audit_seal': True, 'active_budget_seconds': 4 * 60 * 60,
                      'checkpoint': 'internal validation best', 'precision': 'fp32', 'amp': False, 'tf32': False,
                      'deterministic': True, 'batch_size': template.batch_size, 'training_vocabulary_only': True,
                      'recalibration': False, 'prediction_rule': 'predict class 1 iff logit_1 > logit_0',
                      'auroc_tie_rule': 'average rank', 'nll': 'stable log-sum-exp'},
        'analysis': {'primary': {name: list(arms) for name, arms in analysis._COMPARISONS.items()},
                     'unit': 'paired training seed', 'confidence': analysis._CONFIDENCE, 'family_confidence': .95,
                     'interval': 'two-sided paired Student t, Bonferroni across two primary contrasts',
                     'df': len(SEEDS) - 1, 't_critical': analysis._T_CRITICAL[len(SEEDS)], 'delta_pp': analysis._DELTA_PP,
                     'bounds': 'strict', 'auxiliary_confidence': .95, 'auxiliary_role': 'pointwise descriptive',
                     'auxiliary': ['signed-binary and magnitude-binary within pow2_l1 and max_gap2',
                                   'within-code mapping differences where both cells exist',
                                   '(signed-max_gap2 minus magnitude-max_gap2) minus '
                                   '(signed-pow2_l1 minus magnitude-pow2_l1)',
                                   'signed versus magnitude under softmax', 'continuous softmax anchor'],
                     'per_arm_metrics': ['correct', 'n', 'accuracy', 'nll', 'auroc', 'class_recall', 'positive_rate'],
                     'overlap': 'full panel first; exact normalized training-text deduplication as sensitivity',
                     'exposure_failure': 'retain results but withhold equal-event-budget interpretation'},
        'authorization': {'training_endorsement': TRAIN_ENDORSEMENT,
                          'evaluation_requires_separate_authorization': True},
    }
    plan_id = digest(body)
    return {**body, 'plan_id': plan_id,
            'cells': [{**cell, 'identity': digest({'plan_id': plan_id, **cell})} for cell in body['cells']]}
