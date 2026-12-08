"""Day 2. These FAIL (NotImplementedError) until it is written src/urlphish/features.py."""

import math

import pytest

from urlphish import features


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://User@Sub.Example.com:8080/a?b=1", "sub.example.com"),
        ("http://192.0.2.17/login", "192.0.2.17"),
        ("example.com/path", "example.com"),
        ("HTTPS://WWW.EXAMPLE.COM", "www.example.com"),
        ("", ""),
    ],
)
def test_extract_host(url, expected):
    assert features.extract_host(url) == expected


@pytest.mark.parametrize(
    "url, strip, expected",
    [
        ("https://www.example.com/a", True, "example.com/a"),
        ("http://example.com/a", True, "example.com/a"),
        ("example.com/a", True, "example.com/a"),
        ("https://www.example.com/a", False, "https://www.example.com/a"),
    ],
)
def test_normalize_url(url, strip, expected):
    assert features.normalize_url(url, strip_scheme_and_www=strip) == expected


def test_shannon_entropy_known_values():
    assert features.shannon_entropy("") == 0.0
    assert features.shannon_entropy("aaaa") == 0.0
    assert features.shannon_entropy("ab") == pytest.approx(1.0)
    assert features.shannon_entropy("abcd") == pytest.approx(2.0)
    # 3 a's and 1 b: -(0.75*log2 .75 + 0.25*log2 .25)
    expected = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    assert features.shannon_entropy("aaab") == pytest.approx(expected)


def test_url_features_has_required_names():
    f = features.url_features("https://www.example.com/a?x=1")
    for name in features.REQUIRED_FEATURES:
        assert name in f, f"missing feature {name}"


def test_url_features_values_simple_url():
    f = features.url_features("https://www.example.com/a/b?x=1&y=2")
    assert f["url_length"] == len("https://www.example.com/a/b?x=1&y=2")
    assert f["host_length"] == len("www.example.com")
    assert f["num_subdomains"] == 1  # "www" is the one subdomain of example.com
    assert f["uses_https"] == 1
    assert f["has_at_symbol"] == 0
    assert f["host_is_ip"] == 0
    assert f["path_depth"] == 2
    assert f["num_query_params"] == 2
    assert f["num_dots"] == 2


def test_url_features_suspicious_url():
    f = features.url_features("http://sample-bank.example@198.51.100.4/a/b/c/d")
    assert f["has_at_symbol"] == 1
    assert f["host_is_ip"] == 1  # the real host is the IP after the "@"
    assert f["uses_https"] == 0
    assert f["path_depth"] == 4
    assert f["num_hyphens"] == 1


def test_url_features_survives_weird_input():
    for weird in ["", "not a url", "http://", "a" * 5000, "https://[::1]/x"]:
        f = features.url_features(weird)
        assert all(isinstance(v, (int, float)) for v in f.values())


def test_build_feature_matrix_shape_and_order(sample_df):
    X = features.build_feature_matrix(sample_df["url"])
    assert len(X) == len(sample_df)
    assert set(features.REQUIRED_FEATURES) <= set(X.columns)
    assert not X.isna().any().any()
    # row order preserved
    assert X["url_length"].tolist() == sample_df["url"].str.len().tolist()


def test_build_feature_matrix_stripped_removes_https_signal(sample_df):
    X = features.build_feature_matrix(sample_df["url"], strip_scheme_and_www=True)
    assert X["uses_https"].nunique() == 1
