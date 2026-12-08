"""Data loading. PRE-WRITTEN so you can start on the interesting parts.

Read this file once and make sure you understand every line; in an interview
"how did you load and label the data?" is a very likely first question.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config

REQUIRED_COLUMNS = [config.URL_COL, config.RAW_LABEL_COL]


def load_dataset(path: str | Path | None = None, max_rows: int | None = None) -> pd.DataFrame:
    """Load the PhiUSIIL CSV and return a small, clean DataFrame.

    Returned columns:
        url      the URL string (str)
        domain   host name as given by the dataset (str); falls back to "" if absent
        is_phish 1 = phishing, 0 = legitimate (int)

    Notes:
    - The UCI file codes legitimate = 1 and phishing = 0. We flip it so that
      the "positive" class is phishing. Everything downstream (precision,
      recall, false-positive rate) assumes positive = phishing.
    - The file starts with a byte-order mark, so we read it with utf-8-sig.
    - We only keep the URL, the domain and the label. All page-content
      columns are dropped on purpose (see data/README.md).
    """
    csv_path = Path(path) if path is not None else config.DEFAULT_CSV
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Download the dataset first - see data/README.md."
        )

    header = pd.read_csv(csv_path, nrows=0, encoding="utf-8-sig").columns
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"CSV is missing required column(s): {missing}")

    usecols = [c for c in (config.URL_COL, config.DOMAIN_COL, config.RAW_LABEL_COL) if c in header]
    raw = pd.read_csv(csv_path, usecols=usecols, encoding="utf-8-sig", nrows=max_rows)

    df = pd.DataFrame(
        {
            config.URL_OUT_COL: raw[config.URL_COL].astype(str),
            config.DOMAIN_OUT_COL: raw[config.DOMAIN_COL].astype(str) if config.DOMAIN_COL in raw else "",
            config.TARGET_COL: (raw[config.RAW_LABEL_COL] == 0).astype(int),
        }
    )
    return df.reset_index(drop=True)
