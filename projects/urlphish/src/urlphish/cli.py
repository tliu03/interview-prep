"""Run the whole pipeline: python -m urlphish [--csv PATH] [--max-rows N]

PRE-WRITTEN glue. It only calls the functions YOU write, in this order:
load -> dedupe -> grouped split -> features -> baseline & main model ->
pick threshold on a validation split -> evaluate on the test set -> save reports/results.json

Until you finish the TODO functions it stops with NotImplementedError, which
tells you which function is still missing.
"""

from __future__ import annotations

import argparse
import json

from . import config, data, evaluate, features, models, splits


def run(csv_path=None, max_rows=None, out_path=None) -> dict:
    df = data.load_dataset(csv_path, max_rows=max_rows)
    df = splits.dedupe_urls(df)
    train_df, test_df = splits.grouped_train_test_split(df)
    # Hold out part of the training data to choose the threshold, so the test set
    # is only used once, at the very end.
    fit_df, val_df = splits.grouped_train_test_split(train_df, test_size=0.2)

    X_fit = features.build_feature_matrix(fit_df[config.URL_OUT_COL])
    X_val = features.build_feature_matrix(val_df[config.URL_OUT_COL])
    X_test = features.build_feature_matrix(test_df[config.URL_OUT_COL])
    y_fit = fit_df[config.TARGET_COL].to_numpy()
    y_val = val_df[config.TARGET_COL].to_numpy()
    y_test = test_df[config.TARGET_COL].to_numpy()

    results: dict = {
        "n_fit": len(fit_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "models": {},
    }
    for name, builder in (("baseline", models.build_baseline), ("main", models.build_main_model)):
        model = builder()
        model.fit(X_fit, y_fit)
        val_scores = models.phishing_scores(model, X_val)
        threshold = models.choose_threshold(y_val, val_scores, max_fpr=0.01)
        test_scores = models.phishing_scores(model, X_test)
        results["models"][name] = evaluate.evaluate_scores(y_test, test_scores, threshold)

    out = out_path or (config.REPORTS_DIR / "results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    return results


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Train and evaluate the phishing-URL detector.")
    p.add_argument("--csv", default=None, help="path to phiusiil.csv (default: data/phiusiil.csv)")
    p.add_argument("--max-rows", type=int, default=None, help="use only the first N rows (for quick tries)")
    args = p.parse_args(argv)
    print(json.dumps(run(args.csv, args.max_rows), indent=2))


if __name__ == "__main__":
    main()
