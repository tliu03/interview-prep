"""Shared pytest fixtures. PRE-WRITTEN."""

import pandas as pd
import pytest

from urlphish import config, data


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    """The tiny made-up dataset (60 rows, half phishing) loaded through YOUR pipeline's loader."""
    return data.load_dataset(config.SAMPLE_CSV)


@pytest.fixture
def toy_labels_scores():
    """Small hand-checkable example: 4 phishing, 6 legit.

    scores: phishing get high scores except one; one legit gets a high score.
    """
    y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    scores = [0.95, 0.90, 0.80, 0.30, 0.85, 0.40, 0.15, 0.10, 0.05, 0.01]
    return y_true, scores
