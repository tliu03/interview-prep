"""De-duplication and train/test splitting. YOU WRITE THIS FILE (Day 4).

The big idea: your test score is only honest if the test set looks like data
the model has NEVER seen. Duplicates and shared domains between train and test
make the score look better than it really is. This is called data leakage and
it is a favourite interview topic.
"""

from __future__ import annotations

import pandas as pd

from . import config


def dedupe_urls(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose `url` text is an exact duplicate; keep the first one. Return a new DataFrame.

    Also: if the SAME url appears with different labels, drop ALL copies of it
    (the label is contradictory, so we cannot trust it). Reset the index.

    TODO(Teresa): implement.
    Hints: df.duplicated(subset=...), df.groupby(...)["is_phish"].nunique().
    Print (in your notebook, not here) how many rows you dropped; you will report it.
    """
    raise NotImplementedError("TODO(Teresa): dedupe_urls")


def grouped_train_test_split(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    seed: int = config.RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into (train_df, test_df) so that NO domain appears in both.

    Requirements (the tests check these):
    - Rows with the same value in the `domain` column go entirely to train or entirely to test.
    - The test set has roughly `test_size` of the rows (within a few percent is fine).
    - Same seed -> same split.
    - Both outputs keep all original columns.

    TODO(Teresa): implement. Two ways: (a) sklearn.model_selection.GroupShuffleSplit,
    (b) shuffle the unique domains yourself with a seeded numpy generator and
    assign them to test until you reach test_size. Either is fine - (b) is a
    nice thing to explain. Be ready to say why a plain random split can leak.
    Tip for (b): convert the unique domains to a plain numpy array / list before
    shuffling (pandas string arrays give a warning with rng.shuffle).
    Search: "GroupShuffleSplit sklearn example".
    """
    raise NotImplementedError("TODO(Teresa): grouped_train_test_split")
