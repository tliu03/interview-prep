"""URL string -> numeric features.

Everything here uses only the URL text: no page downloads, no lookups. The
functions never raise on odd input (empty string, missing scheme, IP host,
very long URL); they fall back to empty or zero values instead.
"""

from __future__ import annotations

import ipaddress
import math
from collections import Counter
from urllib.parse import parse_qsl, urlsplit

import pandas as pd

# Features the tests rely on. More are added in url_features().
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
    """Return the URL unchanged, or without a leading scheme and ``www.``.

    ``https://www.example.com/a`` -> ``example.com/a`` when
    ``strip_scheme_and_www`` is True. Used for the shortcut ablation.
    """
    if not strip_scheme_and_www:
        return url
    out = url
    lowered = out.lower()
    for prefix in ("https://", "http://"):
        if lowered.startswith(prefix):
            out = out[len(prefix):]
            break
    if out.lower().startswith("www."):
        out = out[4:]
    return out


def _split(url: str):
    """urlsplit that also finds the host when the scheme is missing."""
    text = url.strip()
    if "://" not in text:
        text = "//" + text
    try:
        return urlsplit(text)
    except ValueError:  # e.g. an unbalanced "[" in an IPv6 host
        return urlsplit("")


def extract_host(url: str) -> str:
    """Lower-case host name, without port or user credentials.

    ``https://User@Sub.Example.com:8080/a?b=1`` -> ``sub.example.com``;
    ``example.com/path`` -> ``example.com``; ``""`` -> ``""``.
    """
    try:
        host = _split(url).hostname
    except ValueError:
        host = None
    return host or ""


def shannon_entropy(text: str) -> float:
    """Shannon entropy of the characters of ``text`` in bits.

    H = -sum_c p(c) * log2 p(c). ``"aaaa"`` -> 0.0, ``"ab"`` -> 1.0, ``""`` -> 0.0.
    Random-looking host names tend to have higher entropy.
    """
    if not text:
        return 0.0
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in Counter(text).values())


def _is_ipv4(host: str) -> bool:
    try:
        ipaddress.IPv4Address(host)
        return True
    except ValueError:
        return False


def url_features(url: str) -> dict[str, float]:
    """All features for one URL as ``{name: value}``.

    Definitions:
        url_length         characters in the whole URL
        host_length        characters in the host
        num_dots           "." in the whole URL
        num_hyphens        "-" in the whole URL
        num_digits         digit characters in the whole URL
        num_special_chars  characters that are not letters, digits, "." or "-"
        num_subdomains     host labels minus 2, never below 0 (0 for an IP host)
        has_at_symbol      1 if "@" is in the URL
        host_is_ip         1 if the host is a dotted IPv4 address
        uses_https         1 if the URL starts with "https://"
        path_depth         non-empty "/"-separated parts of the path
        num_query_params   key=value pairs after "?"
        host_entropy       Shannon entropy of the host
    plus: digit_ratio, letter_ratio, host_digit_count, tld_length, longest_label,
    path_length, query_length, has_port, has_www, num_slashes_in_path_chars.
    """
    url = url if isinstance(url, str) else ""
    parts = _split(url)
    host = extract_host(url)
    is_ip = _is_ipv4(host)
    labels = [l for l in host.split(".") if l] if host else []
    path = parts.path or ""
    n = len(url)
    digits = sum(c.isdigit() for c in url)
    letters = sum(c.isalpha() for c in url)
    try:
        has_port = int(parts.port is not None)
    except ValueError:
        has_port = 1  # a port field that does not parse is itself unusual
    return {
        "url_length": n,
        "host_length": len(host),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_digits": digits,
        "num_special_chars": sum(not (c.isalnum() or c in ".-") for c in url),
        "num_subdomains": 0 if (is_ip or not labels) else max(len(labels) - 2, 0),
        "has_at_symbol": int("@" in url),
        "host_is_ip": int(is_ip),
        "uses_https": int(url.lower().startswith("https://")),
        "path_depth": sum(1 for p in path.split("/") if p),
        "num_query_params": len(parse_qsl(parts.query or "", keep_blank_values=True)),
        "host_entropy": shannon_entropy(host),
        "digit_ratio": digits / n if n else 0.0,
        "letter_ratio": letters / n if n else 0.0,
        "host_digit_count": sum(c.isdigit() for c in host),
        "tld_length": 0 if (is_ip or len(labels) < 2) else len(labels[-1]),
        "longest_label": max((len(l) for l in labels), default=0),
        "path_length": len(path),
        "query_length": len(parts.query or ""),
        "has_port": has_port,
        "has_www": int(host.startswith("www.")),
        "num_slashes_in_path_chars": path.count("/"),
    }


def build_feature_matrix(urls, strip_scheme_and_www: bool = False) -> pd.DataFrame:
    """One row of features per URL, in the order given.

    With ``strip_scheme_and_www=True`` each URL goes through ``normalize_url``
    first. ``uses_https`` and ``has_www`` then become constant 0, because the
    prefix they look at has been removed.
    """
    rows = [url_features(normalize_url(u, strip_scheme_and_www)) for u in list(urls)]
    return pd.DataFrame(rows, columns=list(url_features("").keys()))
