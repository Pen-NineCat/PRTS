"""Count-only PA2 accuracy analysis; no benchmark I/O or training dependencies."""

from fractions import Fraction
from math import sqrt


_SEEDS = tuple(range(10))
_SP, _SX, _SS = "signed-pow2_l1", "signed-max_gap2", "signed-softmax"
_MP, _MX, _MS = "magnitude-pow2_l1", "magnitude-max_gap2", "magnitude-softmax"
_BP, _BX, _CS = "binary-pow2_l1", "binary-max_gap2", "continuous-softmax"
_ARMS = (_SP, _SX, _SS, _MP, _MX, _MS, _BP, _BX, _CS)
_PRIMARY = {"qk_sign": (_SP, _MP), "signed_mapping": (_SX, _SP)}
_AUXILIARY = {
    "signed_minus_binary_pow2_l1": {_SP: 1, _BP: -1},
    "magnitude_minus_binary_pow2_l1": {_MP: 1, _BP: -1},
    "signed_minus_binary_max_gap2": {_SX: 1, _BX: -1},
    "magnitude_minus_binary_max_gap2": {_MX: 1, _BX: -1},
    "signed_max_gap2_minus_pow2_l1": {_SX: 1, _SP: -1},
    "signed_softmax_minus_pow2_l1": {_SS: 1, _SP: -1},
    "signed_softmax_minus_max_gap2": {_SS: 1, _SX: -1},
    "magnitude_max_gap2_minus_pow2_l1": {_MX: 1, _MP: -1},
    "magnitude_softmax_minus_pow2_l1": {_MS: 1, _MP: -1},
    "magnitude_softmax_minus_max_gap2": {_MS: 1, _MX: -1},
    "binary_max_gap2_minus_pow2_l1": {_BX: 1, _BP: -1},
    "mapping_by_polarity": {_SX: 1, _MX: -1, _SP: -1, _MP: 1},
    "signed_minus_magnitude_softmax": {_SS: 1, _MS: -1},
}

# Two-sided Student t quantiles for df=9. The primary constant is recorded
# in the frozen training protocol; use its exact decimal for strict bounds.
_T_PRIMARY = Fraction("2.6850108468164553")
_T_AUXILIARY = Fraction("2.2621571628540993")
_DELTA = Fraction(1, 2)


def _validate(correct_by_seed: dict[int, dict[str, int]], n_rows: int) -> None:
    if type(n_rows) is not int or n_rows <= 0:
        raise ValueError("n_rows must be a positive integer")
    if (not isinstance(correct_by_seed, dict)
            or any(type(seed) is not int for seed in correct_by_seed)
            or correct_by_seed.keys() != set(_SEEDS)):
        raise ValueError("PA2 analysis requires exactly the integer seeds 0 through 9")
    for seed in _SEEDS:
        cells = correct_by_seed[seed]
        if not isinstance(cells, dict) or cells.keys() != set(_ARMS):
            raise ValueError(f"seed {seed}: expected exactly the nine PA2 arms")
        for arm in _ARMS:
            correct = cells[arm]
            if type(correct) is not int or not 0 <= correct <= n_rows:
                raise ValueError(f"seed {seed}, arm {arm}: correct must be an integer in [0, n_rows]")


def _interval(values: list[int], n_rows: int, critical: Fraction) -> tuple[dict, Fraction, Fraction]:
    n = len(_SEEDS)
    total = sum(values)
    sum_squares = sum(value * value for value in values)
    scale = Fraction(100, n_rows)
    mean = (total * scale) / n
    variance = (scale**2) * Fraction(n * sum_squares - total**2, n * (n - 1))
    half_width_squared = critical**2 * variance / n
    half_width = sqrt(float(half_width_squared))
    mean_pp = float(mean)
    return ({
        "mean_pp": mean_pp,
        "sample_sd_pp": sqrt(float(variance)),
        "ci_pp": [mean_pp - half_width, mean_pp + half_width],
    }, mean, half_width_squared)


def _verdict(mean: Fraction, half_width_squared: Fraction) -> str:
    # Where the mean is on the qualifying side of a bound, compare the
    # squared distance to the squared half-width. No rounded CI endpoint
    # participates in a strict comparison (also when the half-width is 0).
    if mean > _DELTA and (mean - _DELTA)**2 > half_width_squared:
        return "practical_advantage"
    if mean < -_DELTA and (mean + _DELTA)**2 > half_width_squared:
        return "reverse_advantage"
    if abs(mean) < _DELTA and (_DELTA - abs(mean))**2 > half_width_squared:
        return "approximately_equivalent"
    return "undetermined"


def summarize(correct_by_seed: dict[int, dict[str, int]], *, n_rows: int) -> dict:
    """Summarize counts for all nine arms, paired by each PA2 seed (0–9).

    ``n_rows`` is the common positive panel size, so synthetic and nonempty
    sensitivity panels can use the same arithmetic. Reject an incomplete or
    invalid matrix with ValueError. The caller owns panel identity and handles
    empty panels, non-accuracy metrics, and equal-event-budget interpretation.

    The result contains raw per-arm counts/accuracy, two primary comparisons,
    and pointwise descriptive auxiliaries (including the absolute continuous
    anchor). All intervals are two-sided in percentage points with sample SD
    across seeds, not rows. Verdicts occur only in the primary comparisons;
    they use exact bounds with the registered decimal t critical, rather than
    the displayed float endpoints. ``undetermined`` is not equivalence.
    """
    _validate(correct_by_seed, n_rows)
    per_arm = {
        arm: {"per_seed": {
            str(seed): {
                "correct": correct_by_seed[seed][arm],
                "accuracy_pp": 100 * correct_by_seed[seed][arm] / n_rows,
            }
            for seed in _SEEDS
        }}
        for arm in _ARMS
    }

    primary = {}
    for name, (left, right) in _PRIMARY.items():
        values, per_seed = [], {}
        for seed in _SEEDS:
            cells = correct_by_seed[seed]
            difference = cells[left] - cells[right]
            values.append(difference)
            per_seed[str(seed)] = {
                "left": {"correct": cells[left], "n": n_rows},
                "right": {"correct": cells[right], "n": n_rows},
                "difference_pp": 100 * difference / n_rows,
            }
        interval, mean, half_width_squared = _interval(values, n_rows, _T_PRIMARY)
        primary[name] = {
            "left_cell": left, "right_cell": right, "per_seed": per_seed,
            **interval, "verdict": _verdict(mean, half_width_squared),
        }

    auxiliary = {}
    for name, terms in _AUXILIARY.items():
        values, per_seed = [], {}
        for seed in _SEEDS:
            counts = {arm: correct_by_seed[seed][arm] for arm in terms}
            difference = sum(counts[arm] * weight for arm, weight in terms.items())
            values.append(difference)
            per_seed[str(seed)] = {"correct_by_arm": counts, "difference_pp": 100 * difference / n_rows}
        interval, _, _ = _interval(values, n_rows, _T_AUXILIARY)
        auxiliary[name] = {"terms": dict(terms), "per_seed": per_seed, **interval}

    anchor_values = [correct_by_seed[seed][_CS] for seed in _SEEDS]
    anchor_interval, _, _ = _interval(anchor_values, n_rows, _T_AUXILIARY)
    df = len(_SEEDS) - 1
    return {
        "n_rows": n_rows, "n_seeds": len(_SEEDS), "seeds": list(_SEEDS),
        "primary": {
            "confidence": 0.975, "family_confidence": 0.95, "df": df, "t_critical": float(_T_PRIMARY),
            "delta_pp": float(_DELTA), "comparisons": primary,
        },
        "auxiliary": {
            "confidence": 0.95, "df": df, "t_critical": float(_T_AUXILIARY),
            "comparisons": auxiliary, "continuous_anchor": {"arm": _CS, **anchor_interval},
        },
        "per_arm": per_arm,
    }
