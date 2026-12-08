"""Evaluation, error analysis and the https/www shortcut ablation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, features, metrics, models, splits


def evaluate_scores(y_true, scores, threshold: float) -> dict:
    """Metrics for the rule ``score >= threshold`` (positive class = phishing).

    Returns precision, recall, f1, fpr, roc_auc, tpr_at_1pct_fpr, threshold and the
    confusion matrix counts.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    tp, fp, tn, fn = metrics.confusion_counts(y, pred)
    return {
        "precision": metrics.precision(y, pred),
        "recall": metrics.recall(y, pred),
        "f1": metrics.f1_score(y, pred),
        "fpr": metrics.false_positive_rate(y, pred),
        "roc_auc": metrics.roc_auc(y, s),
        "tpr_at_1pct_fpr": metrics.tpr_at_fpr(y, s, max_fpr=0.01),
        "threshold": threshold,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def worst_errors(test_df: pd.DataFrame, scores, threshold: float, n: int = 20) -> dict[str, pd.DataFrame]:
    """The ``n`` most confident mistakes of each kind.

    ``false_negatives``: phishing with the lowest scores below the threshold.
    ``false_positives``: legitimate URLs with the highest scores at or above it.
    Columns: url, is_phish, score.
    """
    d = pd.DataFrame(
        {
            "url": test_df[config.URL_OUT_COL].to_numpy(),
            "is_phish": test_df[config.TARGET_COL].to_numpy(),
            "score": np.asarray(scores, dtype=float),
        }
    )
    fn = d[(d.is_phish == 1) & (d.score < threshold)].sort_values("score", ascending=True).head(n)
    fp = d[(d.is_phish == 0) & (d.score >= threshold)].sort_values("score", ascending=False).head(n)
    return {"false_negatives": fn.reset_index(drop=True), "false_positives": fp.reset_index(drop=True)}


def shortcut_ablation(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Train the main model on raw URLs and on URLs with scheme and ``www.`` removed.

    In the PhiUSIIL file almost every legitimate URL starts with ``https://www.``,
    so a model can lean on that prefix. Both settings use the same split and seed;
    the threshold comes from a validation part of the training data (FPR <= 1%).
    Returns columns: setting, tpr_at_1pct_fpr, precision, recall.
    """
    fit_df, val_df = splits.grouped_train_test_split(train_df, test_size=0.2)
    rows = []
    for setting, strip in (("raw", False), ("stripped", True)):
        X = {
            name: features.build_feature_matrix(frame[config.URL_OUT_COL], strip_scheme_and_www=strip)
            for name, frame in (("fit", fit_df), ("val", val_df), ("test", test_df))
        }
        model = models.build_main_model().fit(X["fit"], fit_df[config.TARGET_COL].to_numpy())
        threshold = models.choose_threshold(
            val_df[config.TARGET_COL].to_numpy(), models.phishing_scores(model, X["val"]), max_fpr=0.01
        )
        out = evaluate_scores(
            test_df[config.TARGET_COL].to_numpy(), models.phishing_scores(model, X["test"]), threshold
        )
        rows.append(
            {
                "setting": setting,
                "tpr_at_1pct_fpr": out["tpr_at_1pct_fpr"],
                "precision": out["precision"],
                "recall": out["recall"],
            }
        )
    return pd.DataFrame(rows)
