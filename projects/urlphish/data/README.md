# Data: PhiUSIIL Phishing URL dataset

We do **not** commit the data (it is about 56 MB). Download it yourself into this folder.

## What it is
- Name: *PhiUSIIL Phishing URL (Website) Dataset*, UCI Machine Learning Repository, dataset id 967
- Size: 235,795 rows (134,850 labelled legitimate, 100,945 labelled phishing), 54 feature columns plus the URL itself
- Creators: Arvind Prasad and Shalini Chandra (2024)
- Page: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- **License: Creative Commons Attribution 4.0 (CC BY 4.0)** - you may use and share it, including in a public repo, as long as you give credit. Keep the citation below in your README.

Citation (as given by UCI):
> Prasad, A., & Chandra, S. (2023). PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning. Computers & Security, 103545. https://doi.org/10.1016/j.cose.2023.103545

## How to download

Option A - one command (macOS / Linux):
```bash
curl -L -o data/phiusiil.csv https://archive.ics.uci.edu/static/public/967/data.csv
```

Option B - browser: open the page above, click **Download**, unzip, and save the CSV as `data/phiusiil.csv`.

Check it worked:
```bash
wc -l data/phiusiil.csv      # about 235,796 lines (header + rows)
head -c 400 data/phiusiil.csv
```

## Columns you will use
| Column | Meaning |
|---|---|
| `URL` | the full URL string. **This is your model's only input.** |
| `Domain` | the host name part of the URL (used to keep the same domain out of both train and test) |
| `label` | **`1` = legitimate, `0` = phishing** (UCI's coding). The loader in `src/urlphish/data.py` flips this into `is_phish` (1 = phishing) so that "positive" means "the thing we want to catch". Verify this on Day 1. |

## Columns you must NOT use as model inputs
The file also has 50+ columns computed from the downloaded web page and from precomputed similarity scores (for example `URLSimilarityIndex`, `LineOfCode`, `HasFavicon`, `HasExternalFormSubmit`...). In a real mail filter you often only have the URL string, and some of these columns almost give away the answer. In this project we use **URL text only**, and you will explain why on Day 6 and in interviews.

Also ignore `FILENAME` (UCI says it can be ignored).

## Known quirk (found while building this scaffold)
In this file, **every** URL labelled legitimate starts with `https://www.` (checked on all 134,850 of them), while only about half of the phishing URLs start with `https://` and about 41% with `https://www.`. A model can "cheat" on that prefix instead of learning anything about phishing. You will measure how much in the ablation step (Day 6) and write it up honestly. Re-check this claim yourself on Day 1 before you repeat it anywhere.

## Tests do not need the big file
`tests/fixtures/sample_urls.csv` is a tiny made-up file with the same column names. `pytest` only uses that.
