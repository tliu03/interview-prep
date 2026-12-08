"""Evaluation metrics written by hand (numpy only).

The tests cross-check them against ``sklearn.metrics``. Convention throughout:
the positive class is phishing = 1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def confusion_counts(y_true, y_pred) -> tuple[int, int, int, int]:
    """Return ``(tp, fp, tn, fn)`` as plain ints."""
    t = np.asarray(y_true).astype(int) == 1
    p = np.asarray(y_pred).astype(int) == 1
    return int((t & p).sum()), int((~t & p).sum()), int((~t & ~p).sum()), int((t & ~p).sum())


def precision(y_true, y_pred) -> float:
    """tp / (tp + fp); 0.0 if nothing was predicted positive."""
    tp, fp, _, _ = confusion_counts(y_true, y_pred)
    return tp / (tp + fp) if (tp + fp) else 0.0


def recall(y_true, y_pred) -> float:
    """tp / (tp + fn); 0.0 if there are no positives."""
    tp, _, _, fn = confusion_counts(y_true, y_pred)
    return tp / (tp + fn) if (tp + fn) else 0.0


def f1_score(y_true, y_pred) -> float:
    """Harmonic mean of precision and recall; 0.0 if both are 0."""
    p, r = precision(y_true, y_pred), recall(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def false_positive_rate(y_true, y_pred) -> float:
    """fp / (fp + tn): the share of legitimate URLs flagged; 0.0 if there are no negatives."""
    _, fp, tn, _ = confusion_counts(y_true, y_pred)
    return fp / (fp + tn) if (fp + tn) else 0.0


def roc_auc(y_true, scores) -> float:
    """ROC-AUC as the probability that a random phishing URL outranks a random legitimate one.

    Computed from average ranks (the Mann-Whitney U statistic); ties count half.
    Returns 0.5 if only one class is present.
    """
    y = np.asarray(y_true).astype(int)
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = pd.Series(np.asarray(scores, dtype=float)).rank(method="average").to_numpy()
    u = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def tpr_at_fpr(y_true, scores, max_fpr: float = 0.01) -> float:
    """Highest recall reachable with a false-positive rate <= ``max_fpr``.

    Sort the scores once from high to low and use cumulative sums to get TP and
    FP at every cut, so it is O(n log n). Cuts only fall between distinct scores,
    because equal scores cannot be separated by a threshold.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    last_of_group = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    tpr = tp[last_of_group] / n_pos
    fpr = fp[last_of_group] / n_neg if n_neg else np.zeros(last_of_group.sum())
    ok = fpr <= max_fpr + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def bootstrap_ci(y_true, scores, metric_fn, n_boot: int = 200, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap interval for ``metric_fn(y_true, scores)``.

    Resamples the rows with replacement ``n_boot`` times and returns the
    ``alpha/2`` and ``1 - alpha/2`` percentiles of the metric. A resample that
    contains a single class is skipped.
    """
    y = np.asarray(y_true)
    s = np.asarray(scores)
    rng = np.random.default_rng(seed)
    n = len(y)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        values.append(metric_fn(y[idx], s[idx]))
    if not values:
        raise ValueError("no bootstrap resample contained both classes")
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
