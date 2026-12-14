"""Binary margin metrics and fixed ten-seed paired summaries for Yelp."""

import math
import statistics

import numpy as np


def metrics(margins, labels) -> dict:
    """Score aligned real 1-D arrays or sequences of logit margins and labels.

    Margins are positive minus negative logits; a zero margin predicts label 0.
    AUROC requires both classes and gives equal-score pairs half credit. NLL is
    mean binary log loss in nats. Counts and metrics are native Python scalars.
    """
    scores = np.asarray(margins)
    targets = np.asarray(labels)
    if scores.ndim != 1 or targets.ndim != 1 or scores.shape != targets.shape:
        raise ValueError("margins and labels must be aligned one-dimensional sequences")
    if scores.dtype.kind not in "biuf":
        raise ValueError("margins must be finite real numbers")
    with np.errstate(over="ignore"):
        logits = scores.astype(np.float64, copy=False)
    if not np.isfinite(logits).all():
        raise ValueError("margins must be finite real numbers")
    if targets.dtype.kind not in "biuf" or not ((targets == 0) | (targets == 1)).all():
        raise ValueError("labels must be binary (0 or 1)")

    positive = targets == 1
    n = scores.size
    n_pos = int(np.count_nonzero(positive))
    n_neg = n - n_pos
    if not n_neg or not n_pos:
        raise ValueError("AUROC requires both label classes")

    predicted_positive = scores > 0
    correct_pos = int(np.count_nonzero(predicted_positive & positive))
    correct_neg = int(np.count_nonzero(~predicted_positive & ~positive))
    correct = correct_pos + correct_neg

    order = np.argsort(scores)
    sorted_scores = scores[order]
    # Reduce each block of exact ties, regardless of internal sort order.
    starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
    pos_per_score = np.add.reduceat(positive[order], starts, dtype=np.int64)
    neg_per_score = np.diff(np.r_[starts, n]) - pos_per_score
    neg_below = np.cumsum(neg_per_score) - neg_per_score
    wins_twice = int(np.sum(pos_per_score * (2 * neg_below + neg_per_score)))

    losses = np.logaddexp(0.0, np.where(positive, -logits, logits))
    # logaddexp is stable per example; guard the sum used by mean as well.
    largest_loss = float(losses.max())
    if largest_loss >= np.finfo(np.float64).max / n:
        nll = float((losses / largest_loss).mean() * largest_loss)
    else:
        nll = float(losses.mean())

    return {
        "accuracy": correct / n,
        "correct": correct,
        "n": n,
        "roc_auc": wins_twice / (2 * n_pos * n_neg),
        "nll": nll,
        "correct_by_label": {"0": correct_neg, "1": correct_pos},
        "predicted_positive": int(np.count_nonzero(predicted_positive)),
    }


def paired_contrast(values, *, scale=1.0) -> dict:
    """Summarize ten already-paired differences in caller-provided seed order.

    Multiply each difference by ``scale`` before reporting; e.g. use 100 for
    percentage points. ``by_seed`` preserves the input order. ``range`` and
    ``ci95`` are two-element lists; SD is the sample SD (df=9), and the
    two-sided confidence interval uses the fixed t critical value 2.262.
    """
    differences = np.asarray(values)
    if differences.shape != (10,) or differences.dtype.kind not in "biuf":
        raise ValueError("paired contrast requires ten finite real differences in seed order")
    multiplier = float(scale)
    if not math.isfinite(multiplier):
        raise ValueError("scale must be finite")
    by_seed = [float(value) * multiplier for value in differences]
    if not all(map(math.isfinite, by_seed)):
        raise ValueError("paired contrast requires ten finite real differences after scaling")

    mean = statistics.mean(by_seed)
    try:
        sd = statistics.stdev(by_seed)
    except OverflowError as exc:
        raise ValueError("paired contrast SD must be finite") from exc
    half_width = (2.262 / math.sqrt(10)) * sd
    ci = [mean - half_width, mean + half_width]
    if not all(map(math.isfinite, ci)):
        raise ValueError("paired contrast confidence interval must be finite")
    return {
        "mean": mean,
        "range": [min(by_seed), max(by_seed)],
        "by_seed": by_seed,
        "sd": sd,
        "ci95": ci,
    }
