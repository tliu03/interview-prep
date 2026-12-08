"""Models. YOU WRITE THIS FILE (Day 4 baseline, Day 5 main model).

Keep it small. One simple baseline and ONE stronger model is enough; the
comparison and the explanation matter more than the model zoo.
"""

from __future__ import annotations

import numpy as np

from . import config


def build_baseline():
    """Return an UNFITTED scikit-learn estimator that is deliberately simple.

    Suggested: LogisticRegression (inside a Pipeline with StandardScaler, because
    features like url_length are on very different scales). Set max_iter high
    enough to converge and use config.RANDOM_SEED where randomness exists.

    The returned object must have .fit(X, y) and .predict_proba(X).

    TODO(Teresa): implement.
    Search: "sklearn Pipeline StandardScaler LogisticRegression".
    """
    raise NotImplementedError("TODO(Teresa): build_baseline")


def build_main_model():
    """Return an UNFITTED, stronger scikit-learn estimator.

    Suggested: RandomForestClassifier or HistGradientBoostingClassifier.
    Pick ONE, set random_state=config.RANDOM_SEED, and be able to say in two
    sentences how it works and why it might beat logistic regression here.

    Must have .fit(X, y) and .predict_proba(X).

    TODO(Teresa): implement.
    """
    raise NotImplementedError("TODO(Teresa): build_main_model")


def phishing_scores(model, X) -> np.ndarray:
    """Return a 1-D numpy array: the model's probability that each row is phishing (class 1).

    Careful: predict_proba returns one column per class. Which column is
    "phishing"? Check model.classes_ rather than assuming.

    TODO(Teresa): implement.
    """
    raise NotImplementedError("TODO(Teresa): phishing_scores")


def choose_threshold(y_true, scores, max_fpr: float = 0.01) -> float:
    """Pick a score threshold on VALIDATION/TRAIN-side data so that FPR <= max_fpr.

    Return the smallest threshold t such that predicting phish when score >= t
    gives a false-positive rate <= max_fpr on (y_true, scores).

    Important concept: choose the threshold on data that is NOT your final test
    set (for example a validation split of the training data), then report the
    test numbers at that fixed threshold. Otherwise you are tuning on the test set.

    TODO(Teresa): implement (you may reuse your metrics functions).
    """
    raise NotImplementedError("TODO(Teresa): choose_threshold")
