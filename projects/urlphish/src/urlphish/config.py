"""Project-wide constants. PRE-WRITTEN (you may change values, but note why)."""

from pathlib import Path

# Repo root = two levels above src/urlphish/
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DEFAULT_CSV = DATA_DIR / "phiusiil.csv"
SAMPLE_CSV = ROOT / "tests" / "fixtures" / "sample_urls.csv"

# Always use the same seed so your numbers can be reproduced.
RANDOM_SEED = 42

# Column names in the UCI file.
URL_COL = "URL"
DOMAIN_COL = "Domain"
RAW_LABEL_COL = "label"  # UCI coding: 1 = legitimate, 0 = phishing

# Column names after data.load_dataset()
TARGET_COL = "is_phish"  # 1 = phishing (what we want to catch), 0 = legitimate
URL_OUT_COL = "url"
DOMAIN_OUT_COL = "domain"

# Fraction of rows held out for the final test.
TEST_SIZE = 0.2
