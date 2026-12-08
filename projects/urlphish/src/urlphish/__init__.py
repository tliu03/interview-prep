"""urlphish - a small phishing-URL detector built with scikit-learn.

Module map:

    config.py    paths, random seed, column names
    data.py      download the CSV at run time; load it and turn the label into `is_phish`
    features.py  URL string -> numeric features
    metrics.py   precision / recall / F1 / FPR / ROC-AUC / TPR-at-FPR / bootstrap CI, by hand
    splits.py    de-duplicate and split by domain without leakage
    models.py    logistic-regression baseline, gradient-boosting model, threshold choice
    evaluate.py  metrics table, confusion matrix, worst errors, shortcut ablation
    cli.py       runs the whole pipeline end to end
"""

__version__ = "0.2.0"
