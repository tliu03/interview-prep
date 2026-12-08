"""Evaluation, error analysis and the ablation. YOU WRITE THIS FILE (Day 5-6)."""

from __future__ import annotations

import pandas as pd

from . import metrics


def evaluate_scores(y_true, scores, threshold: float) -> dict[str, float]:
    """Return a dict of metrics for predictions `score >= threshold`.

    Required keys: "precision", "recall", "f1", "fpr", "tpr_at_1pct_fpr", "threshold".
    Use YOUR functions from metrics.py (not sklearn).

    TODO(Teresa): implement.
    """
    raise NotImplementedError("TODO(Teresa): evaluate_scores")


def worst_errors(test_df: pd.DataFrame, scores, threshold: float, n: int = 20) -> dict[str, pd.DataFrame]:
    """Find the URLs the model gets most wrong.

    Return {"false_negatives": df1, "false_positives": df2} where
    - false_negatives = truly phishing but score < threshold, the n with the LOWEST scores
    - false_positives = truly legitimate but score >= threshold, the n with the HIGHEST scores
    Each DataFrame has columns: url, is_phish, score (sorted as described).
    `test_df` has columns url / domain / is_phish; `scores[i]` belongs to row i.

    This is where you learn something: LOOK at these URLs and write down WHY the
    model was fooled (short URL? no subdomain? looks like a normal site?).

    TODO(Teresa): implement.
    """
    raise NotImplementedError("TODO(Teresa): worst_errors")


def shortcut_ablation(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Measure how much the model leans on the easy https / www shortcut.

    Train and evaluate the main model twice:
      (a) features from the raw URLs,
      (b) features from URLs with scheme and "www." removed (strip_scheme_and_www=True).
    Return a DataFrame with one row per setting and columns
        setting, tpr_at_1pct_fpr, precision, recall
    where setting is "raw" or "stripped". Use the same split and seed for both.

    Put the finding (and your explanation) into the README. A large gap means the
    dataset has a shortcut the model can exploit; saying so honestly is a STRENGTH.

    TODO(Teresa): implement using features.build_feature_matrix, models.*, metrics.*.
    """
    raise NotImplementedError("TODO(Teresa): shortcut_ablation")
