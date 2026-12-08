# Data: PhiUSIIL Phishing URL dataset

The data is **not** committed (about 55 MB, and `data/*.csv` is git-ignored). It is downloaded at run time.

## What it is
- Name: *PhiUSIIL Phishing URL (Website) Dataset*, UCI Machine Learning Repository, dataset id 967
- Size (from the UCI page): 235,795 rows (134,850 legitimate, 100,945 phishing)
- Creators: Arvind Prasad and Shalini Chandra
- Page: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- **License: Creative Commons Attribution 4.0 (CC BY 4.0)**, as stated on the UCI page. Use and sharing are allowed with attribution, so the citation below stays in the README.

Citation (as given by UCI):
> Prasad, A. & Chandra, S. (2024). PhiUSIIL Phishing URL (Website) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.1016/j.cose.2023.103545

## How to download

```bash
python -m urlphish --download      # saves data/phiusiil.csv if it is not there yet
```

or by hand:

```bash
curl -L -o data/phiusiil.csv https://archive.ics.uci.edu/static/public/967/data.csv
```

Check:

```bash
wc -l data/phiusiil.csv      # 235,796 lines (header + rows) when I downloaded it
```

## Columns used
| Column | Meaning |
|---|---|
| `URL` | the full URL string; the model's only input |
| `Domain` | the host name; used only to keep a domain out of more than one split |
| `label` | **`1` = legitimate, `0` = phishing** (UCI's coding). `src/urlphish/data.py` flips it into `is_phish` (1 = phishing) so that "positive" means the class to catch |

## Columns not used
The file also has about 50 columns computed from the downloaded web page and from precomputed similarity scores (for example `URLSimilarityIndex`, `LineOfCode`, `HasFavicon`). I do not use them: a mail filter often has only the URL, and some of these columns come close to giving the answer away. `FILENAME` can be ignored (UCI says so).

## A quirk of this file
Counted on the downloaded file: all 134,850 legitimate URLs start with `https://www.`, while 48.7% of the phishing URLs start with `https://` and 41.7% contain `://www.`. A model can lean on that prefix instead of learning anything about phishing. The README reports an ablation that removes it.

## Tests do not need the big file
`tests/fixtures/sample_urls.csv` is a tiny made-up file with the same column names (the domains use reserved `.example` / `.test` names). `pytest` only uses that.
