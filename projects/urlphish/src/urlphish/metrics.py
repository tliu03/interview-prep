"""Evaluation metrics written BY HAND. YOU WRITE THIS FILE (Day 3).

Why not just call sklearn.metrics? You may (and should) use sklearn to CHECK
your answers - the tests do exactly that. But writing them yourself is the
quickest way to really understand them, and "precision vs recall" is the first
thing an interviewer asks about a classifier.

Convention everywhere in this project: positive class = phishing = 1.
"""

from __future__ import annotations

import numpy as np


def confusion_counts(y_true, y_pred) -> tuple[int, int, int, int]:
    """Return (tp, fp, tn, fn) as plain ints.

    tp: truly phishing, predicted phishing      fp: truly legit, predicted phishing
    tn: truly legit, predicted legit            fn: truly phishing, predicted legit

    TODO(Teresa): implement with numpy boolean masks (no loops needed).
    Search: "numpy count where both arrays equal 1".
    """
    raise NotImplementedError("TODO(Teresa): confusion_counts")


def precision(y_true, y_pred) -> float:
    """tp / (tp + fp). If nothing was predicted positive, return 0.0 (do not divide by zero).

    In words: "of the URLs we flagged, how many were really phishing?"

    TODO(Teresa): implement using confusion_counts.
    """
    raise NotImplementedError("TODO(Teresa): precision")


def recall(y_true, y_pred) -> float:
    """tp / (tp + fn). If there are no true positives to find, return 0.0.

    In words: "of all the phishing URLs, how many did we catch?"

    TODO(Teresa): implement using confusion_counts.
    """
    raise NotImplementedError("TODO(Teresa): recall")


def f1_score(y_true, y_pred) -> float:
    """Harmonic mean of precision and recall: 2PR / (P + R). Return 0.0 if P + R == 0.

    TODO(Teresa): implement.
    """
    raise NotImplementedError("TODO(Teresa): f1_score")


def false_positive_rate(y_true, y_pred) -> float:
    """fp / (fp + tn): the share of legitimate URLs we wrongly flag. 0.0 if there are no negatives.

    Why it matters: in a mail filter, flagging a real bank email as phishing is
    expensive. Often you pick the threshold by saying "at most 1% false alarms".

    TODO(Teresa): implement.
    """
    raise NotImplementedError("TODO(Teresa): false_positive_rate")


def tpr_at_fpr(y_true, scores, max_fpr: float = 0.01) -> float:
    """Highest recall (TPR) you can get while keeping the false-positive rate <= max_fpr.

    `scores` are model scores/probabilities of being phishing (higher = more phishing).
    Idea: try every distinct score as a threshold (predict phish if score >= threshold),
    compute FPR and TPR for each, and return the best TPR among thresholds whose
    FPR <= max_fpr. Return 0.0 if no threshold qualifies.

    TODO(Teresa): implement by hand (sort scores, sweep thresholds). It is fine
    if it is O(n log n). Do NOT call sklearn.metrics.roc_curve inside this
    function - use it only in the test to cross-check you.
    PERFORMANCE WARNING: recomputing TP/FP from scratch for every threshold is O(n^2)
    and will take many minutes on ~45,000 test rows. Sort the scores once (high to
    low), then use cumulative sums (numpy cumsum) to get TP and FP at every cut.
    Search: "ROC curve how it is computed by sweeping a threshold", "numpy cumsum".
    """
    raise NotImplementedError("TODO(Teresa): tpr_at_fpr")


def bootstrap_ci(y_true, scores, metric_fn, n_boot: int = 200, alpha: float = 0.05, seed: int = 0):
    """Bootstrap confidence interval for any metric_fn(y_true, scores) -> float.

    Resample the test set WITH replacement n_boot times, compute the metric on
    each resample, and return (lower, upper) = the alpha/2 and 1-alpha/2
    percentiles of those values (default: a 95% interval).

    Why: one number like "recall = 0.93" hides uncertainty. A confidence
    interval shows you understand sampling variability (probability and
    statistics).

    TODO(Teresa): implement with np.random.default_rng(seed) and np.percentile.
    Search: "bootstrap confidence interval numpy".
    """
    raise NotImplementedError("TODO(Teresa): bootstrap_ci")
