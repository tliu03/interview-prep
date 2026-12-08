"""De-duplication and a domain-grouped train/test split.

A test score is only honest if the test set looks like data the model has never
seen. Exact duplicates and shared domains across train and test leak
information, so both are removed here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def dedupe_urls(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate URLs and return a new, re-indexed DataFrame.

    A URL that appears with conflicting labels is dropped entirely (the label
    cannot be trusted). Otherwise the first copy is kept.
    """
    nlabels = df.groupby(config.URL_OUT_COL)[config.TARGET_COL].transform("nunique")
    out = df[nlabels == 1]
    out = out.drop_duplicates(subset=config.URL_OUT_COL, keep="first")
    return out.reset_index(drop=True)


def grouped_train_test_split(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    seed: int = config.RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into ``(train_df, test_df)`` so no domain appears in both.

    The unique domains are shuffled with a seeded numpy generator and added to
    the test set until it holds about ``test_size`` of the rows. A row with an
    empty domain is grouped by its URL instead. Same seed gives the same split.
    """
    key = df[config.DOMAIN_OUT_COL].where(df[config.DOMAIN_OUT_COL].astype(str) != "", df[config.URL_OUT_COL])
    sizes = key.value_counts()
    domains = np.array(sorted(sizes.index.tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(domains)
    target = test_size * len(df)
    counts = sizes.reindex(domains).to_numpy()
    n_test_domains = int(np.searchsorted(np.cumsum(counts), target, side="left")) + 1
    test_domains = set(domains[:n_test_domains].tolist())
    is_test = key.isin(test_domains).to_numpy()
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
