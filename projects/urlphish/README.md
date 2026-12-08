# urlphish: a phishing-URL detector

I built an end-to-end machine-learning pipeline that decides whether a URL is phishing using **only the URL string**. It extracts features by hand, splits the data so that no domain appears in two splits, trains a logistic-regression baseline and a gradient-boosting model, picks the decision threshold on a validation split, and reports precision, recall, F1, ROC-AUC, TPR at 1% false-positive rate and a confusion matrix on a held-out test split. It also measures how much the result depends on a prefix shortcut in the dataset. It is a learning project, not a production mail filter.

## What I did

- **Features from the URL text only** (`features.py`): 23 features such as URL and host length, dots, hyphens, digits, special characters, subdomain count, `@`, IP host, `https`, path depth, query parameters and the Shannon entropy of the host. No page content and no lookups, because a mail filter often has only the URL.
- **Metrics written by hand** (`metrics.py`): confusion counts, precision, recall, F1, false-positive rate, ROC-AUC (rank statistic), TPR at a fixed FPR (one sort plus cumulative sums), and a bootstrap confidence interval. The tests check them against `scikit-learn`.
- **No leakage** (`splits.py`): exact duplicate URLs are dropped, and a URL that appears with conflicting labels is dropped entirely. The split is by domain, so no domain is in more than one of train, validation and test.
- **Two models** (`models.py`): standardised logistic regression as the baseline, and `HistGradientBoostingClassifier` as the stronger model.
- **Threshold chosen on validation** (`models.choose_threshold`): the smallest threshold with a false-positive rate of at most 1% on the validation split. It is then frozen and applied once to the test split.
- **Shortcut ablation** (`evaluate.shortcut_ablation`): retrain with the scheme and `www.` removed from every URL.

## Dataset (downloaded at run time, never committed)

- **Name:** PhiUSIIL Phishing URL (Website) Dataset, UCI Machine Learning Repository, [dataset 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset). I read these details on the UCI page: 235,795 URLs (134,850 legitimate, 100,945 phishing), donated 3/3/2024, license **CC BY 4.0**.
- **Citation (as given by UCI):** Prasad, A. & Chandra, S. (2024). PhiUSIIL Phishing URL (Website) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.1016/j.cose.2023.103545
- **Label coding:** in the raw file `label = 1` is legitimate and `label = 0` is phishing. `data.py` flips this into `is_phish` (1 = phishing). I only use the `URL` and `Domain` columns; the page-content columns are not used.
- The CSV (about 55 MB) is git-ignored. `python -m urlphish --download` fetches it from `https://archive.ics.uci.edu/static/public/967/data.csv` into `data/phiusiil.csv`.

## Setup and run

Python 3.10 or newer, from this folder:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

pytest                                   # 51 tests, use a tiny made-up fixture, no download needed
python -m urlphish --download            # fetch the dataset at run time (once)
python -m urlphish                       # full run, writes reports/results.json (about 40 s on my iMac)
python -m urlphish --max-rows 20000      # quick try on the first 20,000 rows
```

Options: `--csv PATH`, `--out PATH`, `--bootstrap N` (95% intervals, default 200, 0 = off), `--no-ablation`.

## Results (one full run, test split)

After removing 425 duplicate or contradictory rows, 235,370 URLs remain. The domain-grouped split gives 150,636 train, 37,660 validation and 47,074 test URLs; 42.1% of the test URLs are phishing. Threshold rule: false-positive rate at most 1% on the validation split, frozen for the test split.

| Model | Precision | Recall | F1 | ROC-AUC | TPR at 1% FPR |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.9871 | 0.9956 | 0.9914 | 0.9983 | 0.9956 |
| Gradient boosting (main) | 0.9870 | 0.9954 | 0.9911 | 0.9982 | 0.9954 |

95% bootstrap intervals (200 resamples of the test split): ROC-AUC 0.9979–0.9987 for the baseline and 0.9978–0.9986 for the main model; TPR at 1% FPR 0.9949–0.9965 and 0.9946–0.9963. The two models are indistinguishable here.

Confusion matrix on the test split (phishing = positive):

| Model | TP | FP | TN | FN |
|---|---|---|---|---|
| Logistic regression | 19,716 | 257 | 27,014 | 87 |
| Gradient boosting | 19,711 | 260 | 27,011 | 92 |

The test false-positive rates are 0.94% and 0.95%, so the validation-chosen threshold carried over.

### The prefix shortcut

In this file every one of the 134,850 legitimate URLs starts with `https://www.`, while only 48.7% of the phishing URLs start with `https://` and 41.7% contain `://www.` (I counted these on the downloaded file). A model can lean on that prefix. When I strip the scheme and `www.` from every URL and retrain the gradient-boosting model, TPR at 1% FPR falls from 0.995 to 0.701 (precision 0.983, recall 0.699 at the validation-chosen threshold). So most of the headline score comes from the prefix. I ran this ablation for the gradient-boosting model only. The 0.99+ numbers above should not be read as how well the model would do on real mail.

### Limits

- A public research dataset, not live traffic; I would expect the scores to drop on real data and I have not tested that.
- Label quality was not audited.
- Only URL-string features; no tuning of the gradient-boosting model; one run, one seed (42) and one split.
- Not a production filter.

## Layout

```
src/urlphish/
  config.py      paths, seed, column names
  data.py        download at run time, load, flip the label
  features.py    URL string to numeric features
  metrics.py     metrics written by hand
  splits.py      de-duplication and domain-grouped split
  models.py      baseline, main model, threshold choice
  evaluate.py    metrics and confusion matrix, worst errors, shortcut ablation
  cli.py         end-to-end run (python -m urlphish)
tests/           pytest, on a small made-up fixture
data/            the CSV is downloaded here and git-ignored
reports/         results.json from a run (git-ignored)
```
