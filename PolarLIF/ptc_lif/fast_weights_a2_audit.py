"""Independent A2 readout and classification audit over selected episodes."""

from fractions import Fraction
from math import ulp

import numpy as np


ATOL = 1e-10
EPS = 1e-12
EXACT_EPS = Fraction(1, 10**12)
CLASSES = 16


def gram_units(keys, encoding):
    """Return integer 8ρ for raw A2 keys, with zero rows allowed for fixtures."""
    keys = np.asarray(keys)
    if keys.ndim != 3 or keys.shape[-1] != 64 or not np.isin(keys, (-1, 0, 1)).all():
        raise ValueError("audit needs raw [K,N,64] keys with entries in {-1,0,1}")
    pos, neg = (keys > 0).sum(axis=-1), (keys < 0).sum(axis=-1)
    if not (((pos == 4) & (neg == 4)) | ((pos == 0) & (neg == 0))).all():
        raise ValueError("integer Gram requires four positive and four negative entries, or zero")
    if encoding == "binary":
        encoded = keys > 0
    elif encoding == "ternary":
        encoded = keys
    elif encoding == "unsigned":
        encoded = keys != 0
    else:
        raise ValueError(f"unknown encoding: {encoding!r}")
    # Accumulate in a wider integer dtype; do not rely on int8 dot-product semantics.
    encoded = encoded.astype(np.int16)
    units = encoded @ encoded.swapaxes(-1, -2)
    return units * (2 if encoding == "binary" else 1)


def _ledger(units, ids, values, prefixes, rule, eta):
    gram = units / 8
    batch = np.arange(len(ids))[:, None, None]
    coefficients = values.copy()
    if rule == "delta":
        ordered = gram[batch, ids[:, :, None], ids[:, None, :]]
        for t in range(ids.shape[1]):
            prior = np.einsum("ks,ksc->kc", ordered[:, t, :t], coefficients[:, :t])
            coefficients[:, t] = eta * (coefficients[:, t] - prior)
    all_queries = gram[batch, np.arange(gram.shape[1])[None, :, None], ids[:, None, :]]
    return {
        phase: np.einsum("kqs,ksc->kqc", all_queries[:, :, :stop], coefficients[:, :stop])
        for phase, stop in prefixes.items()
    }


def _exact_coefficients(units, ids, labels, rule, eta):
    """Scalar rational ledger, created lazily for episodes with a decision mismatch."""
    cosines = tuple(Fraction(i, 8) for i in range(-8, 9))
    coefficients = []
    for t, (key, label) in enumerate(zip(ids, labels, strict=True)):
        coefficient = [Fraction(int(c == label)) for c in range(CLASSES)]
        if rule == "delta":
            for unit, previous in zip(units[key, ids[:t]], coefficients, strict=True):
                if unit:
                    rho = cosines[unit + 8]
                    for c, value in enumerate(previous):
                        if value:
                            coefficient[c] -= rho * value
            coefficient = [eta * value for value in coefficient]
        coefficients.append(coefficient)
    return coefficients


def _exact_query(units, ids, coefficients, query, stop):
    row = [Fraction(0)] * CLASSES
    for unit, coefficient in zip(units[query, ids[:stop]], coefficients[:stop], strict=True):
        if unit:
            rho = Fraction(int(unit), 8)
            for c, value in enumerate(coefficient):
                if value:
                    row[c] += rho * value
    return row


def _classify(logits, targets, initial):
    winners = np.argmax(logits >= logits.max(axis=-1, keepdims=True) - EPS, axis=-1)
    target = np.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    initial_value = np.take_along_axis(logits, initial[..., None], axis=-1)[..., 0]
    competitors = np.where(np.arange(CLASSES) != targets[..., None], logits, -np.inf)
    return winners, target - competitors.max(axis=-1), target - initial_value


def _metrics(readouts, classified, targets):
    m = targets.shape[1] // 2
    o, r = slice(0, m), slice(m, None)
    top1, margin, new_old = classified["final"]
    correct_o = (top1[:, o] == targets[:, o]).sum(axis=-1)
    result = {
        "o_top1_count": correct_o,
        "o_n": np.full(len(targets), m),
        "o_margin_mean": margin[:, o].mean(axis=-1),
        "o_margin_le_eps_count": (margin[:, o] <= EPS).sum(axis=-1),
        "o_margin_p10": np.percentile(margin[:, o], 10, axis=-1, method="linear"),
        "r_success_count": (margin[:, r] > EPS).sum(axis=-1),
        "r_n": np.full(len(targets), m),
        "r_top1_count": (top1[:, r] == targets[:, r]).sum(axis=-1),
        "r_new_old_mean": new_old[:, r].mean(axis=-1),
        "r_new_old_tie_count": (np.abs(new_old[:, r]) <= EPS).sum(axis=-1),
    }
    residual = readouts["final"] - (np.arange(CLASSES) == targets[..., None])
    bias = residual.mean(axis=-1, keepdims=True)
    for group, where in (("o", o), ("r", r)):
        result[f"{group}_se"] = np.square(residual[:, where]).sum(axis=-1).mean(axis=-1)
        result[f"{group}_bias"] = CLASSES * np.square(bias[:, where, 0]).mean(axis=-1)
        result[f"{group}_centered"] = np.square(residual[:, where] - bias[:, where]).sum(axis=-1).mean(axis=-1)
    if "before" in classified:
        top1_before, margin_before, _ = classified["before"]
        pre_correct = (top1_before[:, o] == targets[:, o]).sum(axis=-1)
        pre_margin = margin_before[:, o].mean(axis=-1)
        result.update(o_pre_top1_count=pre_correct, o_pre_margin_mean=pre_margin,
                      o_delta_top1=(correct_o - pre_correct) / m,
                      o_delta_margin=result["o_margin_mean"] - pre_margin)
    return result


def _max_deviation(actual, expected, name):
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"audit {name}: shape mismatch or nonfinite data")
    difference = np.abs(actual - expected)
    maximum = float(difference.max())
    if maximum > ATOL:
        index = tuple(int(i) for i in np.unravel_index(difference.argmax(), difference.shape))
        raise ValueError(f"audit {name}: absolute deviation {maximum:.17g} at index {index} exceeds {ATOL}")
    return maximum


def _boundary_record(kind, episode, query, phase, actual, reference, exact, target, old, steps):
    """Prove a discrepancy crosses the epsilon comparison within score roundoff."""
    if kind == "top1":
        # Of the two divergent winners, the smaller index qualified on only one side.
        smaller_winner = min(actual[0], reference[0])
        exact_max = max(exact)
        exact_value = exact_max - exact[smaller_winner]
        exact_decision = next(c for c, value in enumerate(exact) if exact_max - value <= EXACT_EPS)
        official_decision, ledger_decision = (int(actual[0]), int(reference[0]))
        official_accepts, ledger_accepts = official_decision < ledger_decision, ledger_decision < official_decision
        official_value = actual[3].max() - actual[3][smaller_winner]
        ledger_value = reference[3].max() - reference[3][smaller_winner]
        exact_accepts = exact_value <= EXACT_EPS
    elif kind == "margin_gt_eps":
        exact_value = exact[target] - max(value for c, value in enumerate(exact) if c != target)
        exact_decision = exact_accepts = exact_value > EXACT_EPS
        official_value, ledger_value = actual[1], reference[1]
        official_decision = official_accepts = bool(official_value > EPS)
        ledger_decision = ledger_accepts = bool(ledger_value > EPS)
    else:
        exact_value = abs(exact[target] - exact[old])
        exact_decision = exact_accepts = exact_value <= EXACT_EPS
        official_value, ledger_value = abs(actual[2]), abs(reference[2])
        official_decision = official_accepts = bool(official_value <= EPS)
        ledger_decision = ledger_accepts = bool(ledger_value <= EPS)

    bounds = []
    for fp, accepts in ((actual, official_accepts), (reference, ledger_accepts)):
        row = [float(value) for value in fp[3]]
        score_error = max(abs(Fraction(value) - rational) for value, rational in zip(row, exact, strict=True))
        # A difference of two scores is 2-Lipschitz in the max norm. Account also
        # for the floating subtraction and the FP64 representation of epsilon.
        operation_error = Fraction(ulp(2 * max(1.0, *map(abs, row))))
        bound = 2 * score_error + operation_error + abs(Fraction(EPS) - EXACT_EPS)
        # The general 1e-10 score tolerance is not a rounding tolerance for
        # classification. Fail closed if the observed drift is not roundoff-sized.
        rounding_budget = 4 * (steps + 64) * operation_error
        if score_error > rounding_budget or (accepts != exact_accepts and abs(exact_value - EXACT_EPS) > bound):
            raise ValueError(f"unexplained audit classification difference: episode {episode}, {phase}, "
                             f"query {query}, {kind}")
        bounds.append(float(bound))
    result = {
        "episode_id": int(episode), "phase": phase, "query_id": int(query), "comparison": kind,
        "official": official_decision, "ledger": ledger_decision, "exact": exact_decision,
        "exact_value": str(exact_value), "epsilon": str(EXACT_EPS),
        "official_roundoff_bound": bounds[0], "ledger_roundoff_bound": bounds[1],
    }
    if kind == "top1":
        result["compared_class"] = int(smaller_winner)
    return result


def _check_classifications(actual, expected, got, want, units, ids, labels, targets, initial,
                           prefixes, episode_ids, rule, eta):
    differences = []
    exact_coefficients = {}
    for phase, stop in prefixes.items():
        fp_top1, fp_margin, fp_new_old = got[phase]
        ledger_top1, ledger_margin, ledger_new_old = want[phase]
        comparisons = {
            "top1": fp_top1 != ledger_top1,
            "margin_gt_eps": (fp_margin > EPS) != (ledger_margin > EPS),
            "new_old_tie": (np.abs(fp_new_old) <= EPS) != (np.abs(ledger_new_old) <= EPS),
        }
        # Check per query, even if opposing decision flips cancel in a group count.
        for k, q in np.argwhere(np.logical_or.reduce(tuple(comparisons.values()))):
            if k not in exact_coefficients:
                exact_coefficients[k] = _exact_coefficients(units[k], ids[k], labels[k], rule, eta)
            exact = _exact_query(units[k], ids[k], exact_coefficients[k], q, stop)
            official = (fp_top1[k, q], fp_margin[k, q], fp_new_old[k, q], actual[phase][k, q])
            ledger = (ledger_top1[k, q], ledger_margin[k, q], ledger_new_old[k, q], expected[phase][k, q])
            for kind, mask in comparisons.items():
                if mask[k, q]:
                    differences.append(_boundary_record(kind, episode_ids[k], q, phase, official, ledger,
                                                        exact, targets[k, q], initial[k, q], stop))
    return differences


def _legacy_checks(keys, ids, values, encoding, rule, prefixes, actual, units):
    """Separate unit-step check against A0/A1; neither is used by the ledger."""
    import torch

    from .fast_weights import recall
    from .fast_weights_batch import append_readout, recall_batched

    deviations = {"a0_recall": {}, "a1_recall": {}}
    with torch.inference_mode():
        queries = torch.from_numpy(np.ascontiguousarray(keys))
        writes = queries[torch.arange(len(keys))[:, None], ids]
        vals = torch.from_numpy(values)
        for phase, stop in prefixes.items():
            a0 = torch.stack([
                recall(w[:stop], v[:stop], q, encoding=encoding, rule=rule)
                for w, v, q in zip(writes, vals, queries, strict=True)
            ])
            a1 = recall_batched(writes[:, :stop], vals[:, :stop], queries, encoding=encoding, rule=rule)
            for name, result in (("a0_recall", a0), ("a1_recall", a1)):
                deviations[name][phase] = _max_deviation(result.numpy(), actual[phase], f"{name}/{phase}")
        if "before" in prefixes:
            t = prefixes["before"]
            index = ids[:, t]
            similarities = units[np.arange(len(keys)), index] / 8
            appended = append_readout(torch.from_numpy(np.ascontiguousarray(actual["before"])),
                                      torch.from_numpy(similarities), torch.from_numpy(np.ascontiguousarray(index)),
                                      vals[:, t], rule=rule)
            deviations["a1_append"] = _max_deviation(appended.numpy(), actual["after"], "a1_append")
    return deviations


def audit(keys, write_ids, write_labels, targets, initial, r1_start, encoding, rule, eta, actual, metrics,
          *, episode_ids=None, expected_gram=None):
    """Verify NumPy coefficient-ledger scores, decisions, and group metrics for an A2 subset.

    ``actual`` is ``(final, before_first_R1, after_first_R1)`` from A2 replay;
    the last two are ``None`` for early branches. Optional ``episode_ids`` label
    diagnostics; ``expected_gram`` is the runner's integer 8ρ array to cross-check.
    Raises ``ValueError`` on failure. Exact boundary resolutions are diagnostic
    only; they never replace the official FP64 classification or counts.
    """
    keys = np.asarray(keys)
    units = gram_units(keys, encoding)
    k, n, _ = keys.shape
    if k == 0 or n < 2 or n % 2:
        raise ValueError("audit needs a nonempty batch with equal, nonempty O and R groups")
    if rule not in ("add", "delta") or not np.isfinite(eta) or not 0 < eta < 2:
        raise ValueError("audit needs add or delta and a finite step in (0, 2)")
    if expected_gram is not None and not np.array_equal(units, expected_gram):
        raise ValueError("audit integer Gram disagrees with the runner")
    if episode_ids is None:
        episode_ids = np.arange(k)
    episode_ids = np.asarray(episode_ids)
    if episode_ids.shape != (k,) or not np.issubdtype(episode_ids.dtype, np.integer):
        raise ValueError("audit needs one integer episode ID per row")

    writes = 3 * n // 2
    ids, labels, targets, initial = map(np.asarray, (write_ids, write_labels, targets, initial))
    for name, array, length, upper in (("write_ids", ids, writes, n), ("write_labels", labels, writes, CLASSES),
                                       ("targets", targets, n, CLASSES), ("initial", initial, n, CLASSES)):
        if (array.shape != (k, length) or not np.issubdtype(array.dtype, np.integer)
                or (array < 0).any() or (array >= upper).any()):
            raise ValueError(f"audit {name}: expected shape {(k, length)} and integer IDs in [0,{upper})")
    ids = ids.astype(np.int64, copy=False)
    final, before, after = actual
    prefixes = {"final": writes}
    scores = {"final": np.asarray(final)}
    if r1_start is not None:
        if not 0 <= r1_start < writes or before is None or after is None:
            raise ValueError("audit needs valid late probe index and both late snapshots")
        prefixes.update(before=r1_start, after=r1_start + 1)
        scores.update(before=np.asarray(before), after=np.asarray(after))
    elif before is not None or after is not None:
        raise ValueError("audit early branch cannot have late probe snapshots")
    if any(logits.dtype != np.float64 for logits in scores.values()):
        raise ValueError("audit needs FP64 scores")
    values = np.eye(CLASSES)[labels]
    expected = _ledger(units, ids, values, prefixes, rule, eta)
    logits_deviation = {phase: _max_deviation(scores[phase], expected[phase], phase) for phase in scores}
    got = {phase: _classify(logits, targets, initial) for phase, logits in scores.items()}
    want = {phase: _classify(logits, targets, initial) for phase, logits in expected.items()}
    boundary_differences = _check_classifications(scores, expected, got, want, units, ids, labels, targets,
                                                   initial, prefixes, episode_ids, rule, Fraction(str(float(eta))))

    # Compare the artifacts both to the ledger and to an independent reduction
    # of official logits. Only boundary differences justified above may alter a count.
    wanted_metrics = _metrics(expected, want, targets)
    official_metrics = _metrics(scores, got, targets)
    metric_deviation = {}
    count_differences = {}
    for name, wanted in wanted_metrics.items():
        if name not in metrics:
            raise ValueError(f"audit missing group metric: {name}")
        reported = np.asarray(metrics[name])
        official = official_metrics[name]
        if np.issubdtype(official.dtype, np.integer) or name == "o_delta_top1":
            is_count = name != "o_delta_top1"
            if ((is_count and not np.issubdtype(reported.dtype, np.integer))
                    or not np.array_equal(reported, official)):
                raise ValueError(f"audit group metric {name}: not the count implied by official logits")
            maximum = float(np.max(np.abs(reported - wanted)))
            if maximum:
                count_differences[name] = int(maximum) if is_count else maximum
            metric_deviation[name] = maximum
        else:
            _max_deviation(reported, official, name + "/official")
            metric_deviation[name] = _max_deviation(reported, wanted, name + "/ledger")

    left, right = np.triu_indices(n, k=1)
    collisions = (units[:, left, right] == 8).sum(axis=-1)
    antipodal = (units[:, left, right] == -8).sum(axis=-1)
    return {
        "episodes": episode_ids.tolist(),
        "max_logits_deviation": logits_deviation,
        "max_metric_deviation": metric_deviation,
        "boundary_differences": boundary_differences,
        "boundary_count_differences": count_differences,
        "collision_pairs": collisions.tolist(),
        "antipodal_pairs": antipodal.tolist(),
        "legacy_unit_step": _legacy_checks(keys, ids, values, encoding, rule, prefixes, scores, units)
        if rule == "add" or eta == 1 else None,
    }
