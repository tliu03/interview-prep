# urlphish — a phishing-URL detector (learning project)

A small, testable Python + scikit-learn project: given only a URL string, decide whether it is phishing.

Work in progress. The package layout, data loader, CLI and pytest tests are in place. The core functions (features, metrics, splits, models, evaluation) are still being written; until then `pytest` fails with `NotImplementedError: TODO(Teresa): ...`, which is expected.

## Why this project

It is meant to close two resume gaps at once:

- a finished Python project a recruiter can open (code, tests, a results table);
- a security-flavored machine-learning example (classification, a baseline, honest metrics, a known dataset shortcut).

It is meant as a finished Python project (code, tests, a results table) and a security-flavored ML example.

## Dataset

- **Name:** PhiUSIIL Phishing URL (Website) Dataset, [UCI ML Repository id 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
- **Size:** 235,795 URLs (134,850 labelled legitimate, 100,945 labelled phishing)
- **License:** [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) — you may use and share it, including in a public repo, if you keep the citation
- **Citation:** Prasad, A., & Chandra, S. (2023). PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning. *Computers & Security*, 103545. https://doi.org/10.1016/j.cose.2023.103545

The CSV is **not** in this repo (~56 MB). Download it yourself:

```bash
curl -L -o data/phiusiil.csv https://archive.ics.uci.edu/static/public/967/data.csv
```

Full column notes, and a known quirk of this file, are in [data/README.md](data/README.md). The model must use **only the URL string**. Do not use the precomputed page-content columns (`URLSimilarityIndex`, `LineOfCode`, `HasFavicon`, …): in a real mail filter you often only have the URL, and some of those columns almost give the answer away.

**Label coding (easy to get backwards):** in the raw UCI file, `label = 1` is legitimate and `label = 0` is phishing. `src/urlphish/data.py` flips this into a column called `is_phish` where **1 = phishing** (the class we want to catch). Verify this yourself on Day 1.

## Setup

Python 3.10 or newer. From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

While the TODOs are still open, this will raise `NotImplementedError` naming the first function you still need to write:

```bash
# unit tests (use a tiny made-up fixture; you do not need the 56 MB file)
pytest

# after your functions exist, a quick try on the first N rows of the real data
python -m urlphish --csv data/phiusiil.csv --max-rows 20000

# full run (writes reports/results.json)
python -m urlphish --csv data/phiusiil.csv
```

`pytest` should start passing module by module as you implement Days 2–6. The pre-written loader tests in `tests/test_data.py` already pass on day one.

## Project layout

```
src/urlphish/     Python package
  config.py       paths, seed, column names          (pre-written)
  data.py         load CSV, flip the label           (pre-written)
  cli.py          end-to-end run                     (pre-written)
  features.py     URL string → numbers               (to do, Day 2)
  metrics.py      precision, recall, TPR@FPR, CI     (to do, Day 3)
  splits.py       de-dupe, domain-grouped split      (to do, Day 4)
  models.py       baseline + main model, threshold   (to do, Days 4–5)
  evaluate.py     metrics table, errors, ablation    (to do, Days 5–6)
tests/            pytest; they fail until the TODOs are implemented
data/             download phiusiil.csv here; do not commit it
notebooks/        optional exploration (see notebooks/README.md)
reports/          results.json and figures you generate
```

## Results (TODO — fill this in after you finish)

Do not invent numbers. Copy them from `reports/results.json` after a full run, and say how you measured them.

| Model | Precision at chosen threshold | Recall | F1 | TPR at 1% FPR | 95% CI (which metric?) |
|---|---|---|---|---|---|
| Baseline (logistic regression, or whatever you used) | [TO CONFIRM after you finish] | | | | |
| Main model (random forest / hist. gradient boosting, or whatever you used) | [TO CONFIRM after you finish] | | | | |
| Main model, features with `https` / `www.` stripped (ablation) | [TO CONFIRM after you finish] | | | | |

- Rows after de-duplication: [TO CONFIRM]
- Train / validation / test sizes (domain-grouped split): [TO CONFIRM]
- Threshold rule: chosen on the **validation** split so false-positive rate ≤ 1%, then frozen and reported on the test set.
- What the model gets wrong, and why (from your error analysis): [TO CONFIRM]
- How much the model leans on the `https://www.` shortcut (ablation finding): [TO CONFIRM]
- Limits: this is a public research dataset, not live mail; results will not transfer to a real filter without retraining. A prefix shortcut in the file can inflate scores — report it rather than hiding it.

## What this is not

This is not a production mail filter and it is not a paper reproduction of PhiUSIIL. It is a one-week learning project whose value is that **you** can explain every function, every metric, and every limitation.
