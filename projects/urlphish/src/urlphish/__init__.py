"""urlphish - a small phishing-URL detector built with scikit-learn.

Module map:

    config.py    PRE-WRITTEN  paths, random seed, column names
    data.py      PRE-WRITTEN  load the CSV and turn the label into `is_phish`
    features.py  YOU WRITE    turn a URL string into numbers
    metrics.py   YOU WRITE    precision / recall / TPR-at-FPR, written by hand
    splits.py    YOU WRITE    de-duplicate and split without leaking domains
    models.py    YOU WRITE    baseline + main model
    evaluate.py  YOU WRITE    error analysis and the "shortcut" ablation
    cli.py       PRE-WRITTEN  glue that runs the whole pipeline end to end
"""

__version__ = "0.1.0"
