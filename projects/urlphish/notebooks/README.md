# notebooks/

Put your exploration notebooks here (for example `01_explore_data.ipynb`).

Rules of thumb:
- Notebooks are for **looking at data and drawing plots**. Anything you want to reuse or test goes into `src/urlphish/`.
- Before you commit a notebook, run *Kernel > Restart & Run All* so the outputs match the code.
- Do not paste the dataset itself into a notebook output (no huge tables).

Suggested notebooks:
1. `01_explore_data.ipynb` - class balance, duplicates, URL length by class, what looks suspicious (Day 1)
2. `02_results_and_errors.ipynb` - ROC / PR curves, threshold choice, the URLs your model gets wrong (Day 6)
