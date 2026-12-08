"""Models: a logistic-regression baseline and a gradient-boosting model.

The baseline is deliberately simple. The main model is a histogram-based
gradient-boosted tree ensemble, which can pick up non-linear interactions
between URL features (for example a long host together with many digits) that a
linear model cannot.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config


def build_baseline():
    """Unfitted logistic regression on standardised features."""
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=config.RANDOM_SEED)),
        ]
    )


def build_main_model():
    """Unfitted histogram gradient-boosting classifier (fixed seed, default tuning)."""
    return HistGradientBoostingClassifier(max_iter=200, random_state=config.RANDOM_SEED)


def phishing_scores(model, X) -> np.ndarray:
    """1-D array of P(phishing) per row, taken from the column for class 1."""
    proba = model.predict_proba(X)
    col = list(model.classes_).index(1)
    return np.asarray(proba[:, col], dtype=float)


def choose_threshold(y_true, scores, max_fpr: float = 0.01) -> float:
    """Smallest threshold ``t`` whose rule ``score >= t`` has FPR <= ``max_fpr``.

    Meant to be called on validation data, not the final test set. If no
    observed score qualifies (heavy ties), returns a value just above the maximum
    score, so nothing is flagged.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    neg = np.sort(s[y == 0])
    n_neg = len(neg)
    candidates = np.unique(s)  # ascending
    if n_neg == 0:
        return float(candidates[0])
    fpr = (n_neg - np.searchsorted(neg, candidates, side="left")) / n_neg
    ok = np.flatnonzero(fpr <= max_fpr + 1e-12)
    if len(ok) == 0:
        return float(np.nextafter(candidates[-1], np.inf))
    return float(candidates[ok[0]])
