"""Tests for the dataset loader and downloader."""

import pytest

from urlphish import config, data


def test_package_imports():
    import urlphish  # noqa: F401
    from urlphish import cli, evaluate, features, metrics, models, splits  # noqa: F401


def test_sample_loads_with_expected_columns(sample_df):
    assert list(sample_df.columns) == ["url", "domain", "is_phish"]
    assert len(sample_df) == 60


def test_label_is_flipped_so_phishing_is_one(sample_df):
    # In the raw file label 0 = phishing. After loading, phishing must be 1.
    row = sample_df[sample_df["url"].str.contains("192.0.2.17")].iloc[0]
    assert row["is_phish"] == 1
    legit = sample_df[sample_df["url"] == "https://www.sample-shop.example"].iloc[0]
    assert legit["is_phish"] == 0
    assert sample_df["is_phish"].sum() == 30


def test_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        data.load_dataset(tmp_path / "nope.csv")


def test_max_rows(sample_df):
    small = data.load_dataset(config.SAMPLE_CSV, max_rows=5)
    assert len(small) == 5


def test_download_dataset_copies_once_and_skips_existing(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("URL,label\nhttps://a.example,1\n")
    dest = tmp_path / "nested" / "phiusiil.csv"
    got = data.download_dataset(dest, url=source.as_uri())
    assert got == dest and dest.read_text() == source.read_text()
    assert not dest.with_suffix(".csv.part").exists()
    source.write_text("changed")
    data.download_dataset(dest, url=source.as_uri())  # already present: not fetched again
    assert dest.read_text().startswith("URL,label")
