"""Day 4. These FAIL (NotImplementedError) until it is written src/urlphish/splits.py."""

import pandas as pd

from urlphish import splits


def _df(rows):
    return pd.DataFrame(rows, columns=["url", "domain", "is_phish"])


def test_dedupe_drops_exact_duplicates_and_resets_index():
    df = _df(
        [
            ("http://a.test/x", "a.test", 1),
            ("http://a.test/x", "a.test", 1),
            ("http://b.test/y", "b.test", 0),
        ]
    )
    out = splits.dedupe_urls(df)
    assert len(out) == 2
    assert list(out.index) == [0, 1]
    assert out["url"].tolist() == ["http://a.test/x", "http://b.test/y"]


def test_dedupe_drops_contradictory_labels_entirely():
    df = _df(
        [
            ("http://a.test/x", "a.test", 1),
            ("http://a.test/x", "a.test", 0),
            ("http://b.test/y", "b.test", 0),
        ]
    )
    out = splits.dedupe_urls(df)
    assert out["url"].tolist() == ["http://b.test/y"]


def test_dedupe_does_not_mutate_input():
    df = _df([("http://a.test/x", "a.test", 1), ("http://a.test/x", "a.test", 1)])
    splits.dedupe_urls(df)
    assert len(df) == 2


def _many_rows():
    rows = []
    for d in range(100):  # 100 domains with 1-3 urls each
        for k in range(1 + d % 3):
            rows.append((f"http://d{d}.test/p{k}", f"d{d}.test", d % 2))
    return _df(rows)


def test_grouped_split_has_no_domain_overlap():
    df = _many_rows()
    train, test = splits.grouped_train_test_split(df, test_size=0.2, seed=0)
    assert set(train["domain"]).isdisjoint(set(test["domain"]))
    assert len(train) + len(test) == len(df)


def test_grouped_split_size_is_close_to_requested():
    df = _many_rows()
    train, test = splits.grouped_train_test_split(df, test_size=0.2, seed=0)
    assert abs(len(test) / len(df) - 0.2) < 0.06


def test_grouped_split_is_reproducible_and_seed_matters():
    df = _many_rows()
    a1, b1 = splits.grouped_train_test_split(df, seed=1)
    a2, b2 = splits.grouped_train_test_split(df, seed=1)
    _, b3 = splits.grouped_train_test_split(df, seed=2)
    assert b1["url"].tolist() == b2["url"].tolist()
    assert b1["url"].tolist() != b3["url"].tolist()


def test_grouped_split_keeps_columns():
    df = _many_rows()
    train, test = splits.grouped_train_test_split(df)
    assert list(train.columns) == list(df.columns) == list(test.columns)
