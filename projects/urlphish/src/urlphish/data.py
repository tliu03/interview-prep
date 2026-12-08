"""Data download and loading for the PhiUSIIL Phishing URL dataset (UCI id 967, CC BY 4.0)."""

from __future__ import annotations

from pathlib import Path

import shutil
import urllib.request

import pandas as pd

from . import config

DATASET_URL = "https://archive.ics.uci.edu/static/public/967/data.csv"

REQUIRED_COLUMNS = [config.URL_COL, config.RAW_LABEL_COL]


def download_dataset(dest: str | Path | None = None, url: str = DATASET_URL) -> Path:
    """Download the CSV (about 55 MB) to ``dest`` unless it is already there.

    The file is fetched at run time and is never committed (``data/*.csv`` is
    git-ignored). It is written to a temporary name first, so an interrupted
    download does not leave a half-written CSV behind.
    """
    path = Path(dest) if dest is not None else config.DEFAULT_CSV
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    tmp.replace(path)
    return path


def load_dataset(path: str | Path | None = None, max_rows: int | None = None) -> pd.DataFrame:
    """Load the PhiUSIIL CSV and return a small, clean DataFrame.

    Returned columns:
        url      the URL string (str)
        domain   host name as given by the dataset (str); falls back to "" if absent
        is_phish 1 = phishing, 0 = legitimate (int)

    Notes:
    - The UCI file codes legitimate = 1 and phishing = 0. It is flipped here so that
      the "positive" class is phishing. Everything downstream (precision,
      recall, false-positive rate) assumes positive = phishing.
    - The file starts with a byte-order mark, so it is read with utf-8-sig.
    - Only the URL, the domain and the label are kept. All page-content
      columns are dropped on purpose (see data/README.md).
    """
    csv_path = Path(path) if path is not None else config.DEFAULT_CSV
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run `python -m urlphish --download` or see data/README.md."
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
