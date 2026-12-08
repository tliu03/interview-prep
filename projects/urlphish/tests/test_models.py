"""Day 4-5. These FAIL (NotImplementedError) until it is written models.py / evaluate.py / metrics.py."""

import numpy as np
import pandas as pd
import pytest

from urlphish import evaluate, models


def _toy_xy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = pd.DataFrame({"a": rng.normal(y * 2.0, 1.0), "b": rng.normal(0, 1, n)})
    return X, y


@pytest.mark.parametrize("builder", [models.build_baseline, models.build_main_model])
def test_models_fit_and_predict_proba(builder):
    X, y = _toy_xy()
    model = builder()
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_models_are_unfitted_and_independent():
    assert models.build_baseline() is not models.build_baseline()
    assert models.build_main_model() is not models.build_main_model()


def test_phishing_scores_is_1d_probability_of_class_one():
    X, y = _toy_xy()
    model = models.build_baseline().fit(X, y)
    s = models.phishing_scores(model, X)
    assert s.shape == (len(X),)
    assert ((0 <= s) & (s <= 1)).all()
    # rows with large "a" are mostly phishing, so they should get higher scores
    assert s[y == 1].mean() > s[y == 0].mean()


def test_choose_threshold_respects_fpr(toy_labels_scores):
    y_true, scores = toy_labels_scores
    t = models.choose_threshold(y_true, scores, max_fpr=1 / 6)
    y = np.array(y_true)
    pred = np.array(scores) >= t
    fpr = (pred & (y == 0)).sum() / (y == 0).sum()
    assert fpr <= 1 / 6 + 1e-9
    # and it should not be needlessly strict: the next lower distinct score would break the limit
    assert pred.sum() >= 3


def test_evaluate_scores_has_required_keys(toy_labels_scores):
    y_true, scores = toy_labels_scores
    out = evaluate.evaluate_scores(y_true, scores, threshold=0.5)
    for key in ["precision", "recall", "f1", "fpr", "tpr_at_1pct_fpr", "threshold"]:
        assert key in out
    # at threshold 0.5: predicted positive = scores 0.95, 0.90, 0.80, 0.85 -> tp=3, fp=1, fn=1
    assert out["precision"] == pytest.approx(3 / 4)
    assert out["recall"] == pytest.approx(3 / 4)
    assert out["threshold"] == 0.5


def test_worst_errors_picks_the_right_rows():
    test_df = pd.DataFrame(
        {
            "url": ["u0", "u1", "u2", "u3", "u4", "u5"],
            "domain": list("abcdef"),
            "is_phish": [1, 1, 0, 0, 1, 0],
        }
    )
    scores = [0.10, 0.90, 0.80, 0.20, 0.30, 0.95]
    out = evaluate.worst_errors(test_df, scores, threshold=0.5, n=1)
    fn, fp = out["false_negatives"], out["false_positives"]
    assert fn["url"].tolist() == ["u0"]  # phishing with the lowest score
    assert fp["url"].tolist() == ["u5"]  # legit with the highest score
    assert {"url", "is_phish", "score"} <= set(fn.columns)
