"""Count-only primary comparisons for PA0 smoke and PA2 benchmark analysis."""

from collections.abc import Iterable
from math import sqrt


_PRIMARY_CELLS = ("signed-pow2_l1", "magnitude-pow2_l1", "signed-max_gap2")
_COMPARISONS = {
    "qk_sign": ("signed-pow2_l1", "magnitude-pow2_l1"),
    "signed_mapping": ("signed-max_gap2", "signed-pow2_l1"),
}
_CONFIDENCE = 0.975
_DELTA_PP = 0.5
# Student t quantiles at 0.9875: df=1 (Cauchy) and df=9 (PA2).
_T_CRITICAL = {2: 25.45169957935708, 10: 2.6850108468164553}


def count_predictions(rows: Iterable[dict[str, int]]) -> dict[str, int]:
    """Count exact label/pred matches in strictly increasing ID order.

    Each row must have exactly the keys ``id``, ``label`` and ``pred`` with
    Python int values (not bool). IDs need not be contiguous. The empty
    iterable gives zero counts; checking expected IDs and size is the caller's
    responsibility. Raise ValueError on a malformed row or iterable.
    """
    if isinstance(rows, (dict, str, bytes)) or not isinstance(rows, Iterable):
        raise ValueError("prediction rows must be an iterable of row dictionaries")

    correct = n = 0
    previous_id = None
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"id", "label", "pred"}:
            raise ValueError(f"prediction row {n} must have exactly id, label and pred")
        if any(type(row[key]) is not int for key in ("id", "label", "pred")):
            raise ValueError(f"prediction row {n} must have integer id, label and pred")
        row_id = row["id"]
        if previous_id is not None and row_id <= previous_id:
            raise ValueError(f"prediction row {n}: IDs must be strictly increasing")
        previous_id = row_id
        correct += int(row["label"] == row["pred"])
        n += 1
    return {"correct": correct, "n": n}


def _verdict(lower: float, upper: float) -> str:
    if lower > _DELTA_PP:
        return "practical_advantage"
    if upper < -_DELTA_PP:
        return "reverse_advantage"
    if lower > -_DELTA_PP and upper < _DELTA_PP:
        return "approximately_equivalent"
    return "undetermined"


def primary_summary(counts: dict[str, dict[str, dict[str, int]]]) -> dict:
    """Return the two paired PA2 comparisons as a JSON-ready dictionary.

    Under ``comparisons``, ``qk_sign`` is signed minus magnitude with pow2_l1;
    ``signed_mapping`` is max_gap2 minus pow2_l1 with signed scores. Each
    comparison gives the ordered cell names, per-seed raw counts and pp
    differences, mean and sample SD in pp, two-sided t interval ``ci_pp``
    (lower, upper), and a numerical ``verdict``. Each seed is one observation.

    Only 2 (synthetic smoke) or 10 (PA2) seed records are accepted. Each must
    have the three primary cells with exact integer ``correct``/``n`` records
    satisfying 0 <= correct <= n, with one common positive panel size across
    cells and seeds. Other cells are ignored. Malformed inputs raise ValueError.

    An interval touching either relevant decision bound does not qualify for
    that verdict. ``undetermined`` is not equivalence: the interval fails all
    three strict criteria. The synthetic interval tests plumbing only. A
    numerical verdict does not establish exposure, audit eligibility or a
    formal interpretation; those checks belong to the benchmark endpoint.
    """
    if not isinstance(counts, dict) or len(counts) not in _T_CRITICAL:
        raise ValueError("primary analysis requires exactly 2 or 10 seeds")
    if any(not isinstance(seed, str) for seed in counts):
        raise ValueError("seed keys must be strings")

    seeds = sorted(counts)
    n_seeds = len(seeds)
    panel_n = None
    for seed in seeds:
        cells = counts[seed]
        if not isinstance(cells, dict):
            raise ValueError(f"seed {seed!r}: expected a cell dictionary")
        for cell in _PRIMARY_CELLS:
            record = cells.get(cell)
            location = f"seed {seed!r}, cell {cell!r}"
            if not isinstance(record, dict) or record.keys() != {"correct", "n"}:
                raise ValueError(f"{location}: expected exactly correct and n")
            correct, n = record["correct"], record["n"]
            if type(correct) is not int or type(n) is not int or n <= 0 or not 0 <= correct <= n:
                raise ValueError(f"{location}: require integer counts with 0 <= correct <= n and n > 0")
            if panel_n is None:
                panel_n = n
            elif n != panel_n:
                raise ValueError(f"{location}: n must equal the common panel size {panel_n}")

    comparisons = {}
    for name, (left_cell, right_cell) in _COMPARISONS.items():
        per_seed = {}
        count_differences = []
        for seed in seeds:
            left = counts[seed][left_cell]
            right = counts[seed][right_cell]
            difference = left["correct"] - right["correct"]
            count_differences.append(difference)
            per_seed[seed] = {
                "left": dict(left),
                "right": dict(right),
                "difference_pp": 100 * difference / panel_n,
            }

        # Compute the sample variance in count units with exact integer
        # arithmetic before converting to squared pp (no cancellation).
        total = sum(count_differences)
        sum_squares = sum(d * d for d in count_differences)
        mean_pp = 100 * total / (n_seeds * panel_n)
        variance_pp = 100**2 * (n_seeds * sum_squares - total**2) / (
            n_seeds * (n_seeds - 1) * panel_n**2
        )
        sample_sd_pp = sqrt(variance_pp)
        half_width = _T_CRITICAL[n_seeds] * sample_sd_pp / sqrt(n_seeds)
        lower, upper = mean_pp - half_width, mean_pp + half_width
        comparisons[name] = {
            "left_cell": left_cell,
            "right_cell": right_cell,
            "per_seed": per_seed,
            "mean_pp": mean_pp,
            "sample_sd_pp": sample_sd_pp,
            "ci_pp": [lower, upper],
            "verdict": _verdict(lower, upper),
        }

    return {
        "n_seeds": n_seeds,
        "confidence": _CONFIDENCE,
        "delta_pp": _DELTA_PP,
        "comparisons": comparisons,
    }
