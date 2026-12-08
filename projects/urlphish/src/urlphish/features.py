"""URL -> numbers. YOU WRITE THIS FILE (Day 2).

Why by hand and not with a library? Because writing these functions is the
part of the project that shows you can program (string handling, edge cases,
tests), and because you will be asked "what features did you use and why?".

Rules:
- Only use the URL string. No downloading pages, no external lookups.
- Standard library (`urllib.parse`, `math`, `collections`) plus pandas is enough.
- Every function must handle weird input without crashing (empty string,
  missing scheme, IP address host, very long URL).
"""

from __future__ import annotations

import pandas as pd

# The features the tests check for. You may ADD more, but keep these names.
REQUIRED_FEATURES = [
    "url_length",
    "host_length",
    "num_dots",
    "num_hyphens",
    "num_digits",
    "num_special_chars",
    "num_subdomains",
    "has_at_symbol",
    "host_is_ip",
    "uses_https",
    "path_depth",
    "num_query_params",
    "host_entropy",
]


def normalize_url(url: str, strip_scheme_and_www: bool = False) -> str:
    """Return the URL as-is, or (if asked) without the leading scheme and "www.".

    "https://www.example.com/a" -> "example.com/a" when strip_scheme_and_www=True.

    This exists for the ablation on Day 6: remove the easy shortcut and see how
    much worse the model gets. Keep it simple and predictable.

    TODO(Teresa): implement.
    Hints: str.lower(), str.startswith(), slicing. Handle "http://", "https://"
    and URLs that have no scheme at all. Search: "python remove prefix from string".
    """
    raise NotImplementedError("TODO(Teresa): normalize_url")


def extract_host(url: str) -> str:
    """Return the host name of a URL in lower case, without port or credentials.

    "https://User@Sub.Example.com:8080/a?b=1" -> "sub.example.com"
    "example.com/path" (no scheme)             -> "example.com"
    ""                                          -> ""

    TODO(Teresa): implement.
    Hints: urllib.parse.urlsplit. Careful: urlsplit only finds the host if the
    URL has "//" in front of it - think about what to do when there is no scheme.
    Search: "python urllib.parse urlsplit hostname".
    """
    raise NotImplementedError("TODO(Teresa): extract_host")


def shannon_entropy(text: str) -> float:
    """Shannon entropy of the characters in `text`, in bits.

    H = - sum_c p(c) * log2 p(c), where p(c) is the fraction of characters equal to c.
    "aaaa" -> 0.0,  "ab" -> 1.0,  "" -> 0.0

    Random-looking host names (typical of generated phishing domains) tend to
    have higher entropy. You must be able to explain this formula in an interview.

    TODO(Teresa): implement.
    Hints: collections.Counter, math.log2. Search: "shannon entropy of a string python".
    """
    raise NotImplementedError("TODO(Teresa): shannon_entropy")


def url_features(url: str) -> dict[str, float]:
    """Compute all features for ONE url and return {feature_name: value}.

    Must contain at least every name in REQUIRED_FEATURES. Definitions
    (write these down in your README too):
        url_length         number of characters in the whole URL
        host_length        number of characters in the host
        num_dots           number of "." in the whole URL
        num_hyphens        number of "-" in the whole URL
        num_digits         number of digit characters in the whole URL
        num_special_chars  characters that are not letters, digits, "." or "-"
        num_subdomains     number of labels in the host minus 2, never below 0
                           ("a.b.example.com" -> 2, "example.com" -> 0)
        has_at_symbol      1 if "@" is in the URL else 0
        host_is_ip         1 if the host is a dotted IPv4 address like 192.168.0.1 else 0
        uses_https         1 if the URL starts with "https://" else 0
        path_depth         number of non-empty "/"-separated parts in the path
        num_query_params   number of key=value pairs after "?"
        host_entropy       shannon_entropy(host)

    All values should be numbers (int/float/bool is fine).

    TODO(Teresa): implement, using extract_host and shannon_entropy.
    Hints: urllib.parse.urlsplit / parse_qsl, ipaddress.ip_address (or a regex)
    for the IP check. Think about URLs without a scheme.
    """
    raise NotImplementedError("TODO(Teresa): url_features")


def build_feature_matrix(urls, strip_scheme_and_www: bool = False) -> pd.DataFrame:
    """Turn a list / Series of URLs into a DataFrame, one row per URL.

    - Columns = feature names from url_features (same order every time).
    - Row i corresponds to urls[i] (keep the order!).
    - If strip_scheme_and_www is True, first pass each URL through
      normalize_url(..., strip_scheme_and_www=True) and then compute the features.
      Note that `uses_https` will then be useless (constant 0) - why? Mention it in your write-up.

    TODO(Teresa): implement.
    Hints: pd.DataFrame([...list of dicts...]). Do not use .apply row by row on
    235k rows if it is too slow; a list comprehension is usually fast enough.
    """
    raise NotImplementedError("TODO(Teresa): build_feature_matrix")
