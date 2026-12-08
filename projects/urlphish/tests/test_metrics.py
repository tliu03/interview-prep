"""Tests for the hand-written metrics. sklearn is used here only to cross-check them."""

import numpy as np
import pytest
from sklearn import metrics as skm

from urlphish import metrics


def test_confusion_counts_toy():
    y_true = [1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0]
    assert metrics.confusion_counts(y_true, y_pred) == (2, 1, 2, 1)  # tp, fp, tn, fn


def test_confusion_counts_returns_python_ints():
    out = metrics.confusion_counts([1, 0], [1, 0])
    assert all(type(v) is int for v in out)


def test_precision_recall_f1_fpr_toy():
    y_true = [1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0]
    assert metrics.precision(y_true, y_pred) == pytest.approx(2 / 3)
    assert metrics.recall(y_true, y_pred) == pytest.approx(2 / 3)
    assert metrics.f1_score(y_true, y_pred) == pytest.approx(2 / 3)
    assert metrics.false_positive_rate(y_true, y_pred) == pytest.approx(1 / 3)


def test_zero_division_cases_return_zero():
    assert metrics.precision([1, 1], [0, 0]) == 0.0  # nothing predicted positive
    assert metrics.recall([0, 0], [1, 1]) == 0.0  # no positives exist
    assert metrics.f1_score([0, 0], [0, 0]) == 0.0
    assert metrics.false_positive_rate([1, 1], [1, 0]) == 0.0  # no negatives exist


def test_matches_sklearn_on_random_data():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 500)
    y_pred = rng.integers(0, 2, 500)
    assert metrics.precision(y_true, y_pred) == pytest.approx(skm.precision_score(y_true, y_pred))
    assert metrics.recall(y_true, y_pred) == pytest.approx(skm.recall_score(y_true, y_pred))
    assert metrics.f1_score(y_true, y_pred) == pytest.approx(skm.f1_score(y_true, y_pred))


def test_tpr_at_fpr_toy(toy_labels_scores):
    y_true, scores = toy_labels_scores
    # 6 negatives; the highest negative score is 0.85 (1 of 6 negatives = FPR 1/6).
    # With max_fpr = 0 you must threshold above 0.85: only 0.95 and 0.90 qualify -> TPR 2/4.
    assert metrics.tpr_at_fpr(y_true, scores, max_fpr=0.0) == pytest.approx(0.5)
    # Allowing FPR up to 1/6 lets threshold drop to 0.80 -> catches 3 of 4 phishing.
    assert metrics.tpr_at_fpr(y_true, scores, max_fpr=1 / 6) == pytest.approx(0.75)
    # Allowing FPR up to 2/6 lets threshold drop to 0.30 (past the 0.40 negative) -> catches all 4
    assert metrics.tpr_at_fpr(y_true, scores, max_fpr=2 / 6) == pytest.approx(1.0)


def test_tpr_at_fpr_matches_sklearn_roc():
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, 2000)
    scores = rng.normal(loc=y_true * 1.2, scale=1.0)
    fpr, tpr, _ = skm.roc_curve(y_true, scores, drop_intermediate=False)
    for max_fpr in (0.01, 0.05, 0.2):
        expected = tpr[fpr <= max_fpr].max()
        assert metrics.tpr_at_fpr(y_true, scores, max_fpr=max_fpr) == pytest.approx(expected)


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(2)
    y_true = rng.integers(0, 2, 400)
    scores = rng.normal(loc=y_true * 2.0, scale=1.0)

    def auc(y, s):
        return skm.roc_auc_score(y, s)

    lo, hi = metrics.bootstrap_ci(y_true, scores, auc, n_boot=100, seed=0)
    point = auc(y_true, scores)
    assert lo < point < hi
    assert hi - lo < 0.2
    # same seed -> same interval
    assert metrics.bootstrap_ci(y_true, scores, auc, n_boot=100, seed=0) == (lo, hi)


def test_roc_auc_matches_sklearn_including_ties():
    rng = np.random.default_rng(3)
    y_true = rng.integers(0, 2, 800)
    scores = np.round(rng.normal(loc=y_true * 0.8, scale=1.0), 1)  # rounding creates ties
    assert metrics.roc_auc(y_true, scores) == pytest.approx(skm.roc_auc_score(y_true, scores))


def test_roc_auc_single_class_is_half():
    assert metrics.roc_auc([1, 1, 1], [0.1, 0.5, 0.9]) == 0.5
