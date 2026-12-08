"""End-to-end run: ``python -m urlphish [--download] [--csv PATH] [--max-rows N]``.

load -> de-duplicate -> domain-grouped split (train / validation / test) ->
URL features -> baseline and main model -> threshold chosen on the validation
split (FPR <= 1%) -> metrics on the test split -> ``reports/results.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import config, data, evaluate, features, metrics, models, splits


def run(csv_path=None, max_rows=None, out_path=None, bootstrap: int = 0, ablation: bool = True) -> dict:
    df_raw = data.load_dataset(csv_path, max_rows=max_rows)
    df = splits.dedupe_urls(df_raw)
    train_df, test_df = splits.grouped_train_test_split(df)
    # Part of the training data is held out to choose the threshold, so the test
    # split is only used once, at the very end.
    fit_df, val_df = splits.grouped_train_test_split(train_df, test_size=0.2)

    X_fit = features.build_feature_matrix(fit_df[config.URL_OUT_COL])
    X_val = features.build_feature_matrix(val_df[config.URL_OUT_COL])
    X_test = features.build_feature_matrix(test_df[config.URL_OUT_COL])
    y_fit = fit_df[config.TARGET_COL].to_numpy()
    y_val = val_df[config.TARGET_COL].to_numpy()
    y_test = test_df[config.TARGET_COL].to_numpy()

    results: dict = {
        "n_rows_raw": len(df_raw),
        "n_rows_after_dedupe": len(df),
        "n_fit": len(fit_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "phishing_share_test": float(y_test.mean()),
        "n_features": int(X_fit.shape[1]),
        "threshold_rule": "smallest validation-split threshold with false-positive rate <= 1%",
        "models": {},
    }
    errors = {}
    for name, builder in (("baseline", models.build_baseline), ("main", models.build_main_model)):
        model = builder().fit(X_fit, y_fit)
        threshold = models.choose_threshold(y_val, models.phishing_scores(model, X_val), max_fpr=0.01)
        test_scores = models.phishing_scores(model, X_test)
        block = evaluate.evaluate_scores(y_test, test_scores, threshold)
        if bootstrap:
            block["ci95"] = {
                "roc_auc": list(metrics.bootstrap_ci(y_test, test_scores, metrics.roc_auc, n_boot=bootstrap)),
                "tpr_at_1pct_fpr": list(
                    metrics.bootstrap_ci(
                        y_test, test_scores, lambda y, s: metrics.tpr_at_fpr(y, s, 0.01), n_boot=bootstrap
                    )
                ),
                "n_boot": bootstrap,
            }
        results["models"][name] = block
        errors[name] = (test_scores, threshold)

    scores, thr = errors["main"]
    worst = evaluate.worst_errors(test_df, scores, thr, n=10)
    results["main_error_counts"] = {
        "false_negatives": results["models"]["main"]["confusion_matrix"]["fn"],
        "false_positives": results["models"]["main"]["confusion_matrix"]["fp"],
    }
    results["main_worst_errors"] = {k: v.to_dict(orient="records") for k, v in worst.items()}
    if ablation:
        results["shortcut_ablation"] = evaluate.shortcut_ablation(train_df, test_df).to_dict(orient="records")

    out = Path(out_path) if out_path else (config.REPORTS_DIR / "results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    return results


def _summary(results: dict) -> str:
    lines = [
        f"rows: {results['n_rows_raw']} raw -> {results['n_rows_after_dedupe']} after de-duplication; "
        f"fit/val/test = {results['n_fit']}/{results['n_val']}/{results['n_test']}",
        f"{'model':9} {'prec':>6} {'recall':>6} {'F1':>6} {'ROC-AUC':>8} {'TPR@1%FPR':>10}   TP / FP / TN / FN",
    ]
    for name, m in results["models"].items():
        cm = m["confusion_matrix"]
        lines.append(
            f"{name:9} {m['precision']:6.4f} {m['recall']:6.4f} {m['f1']:6.4f} {m['roc_auc']:8.4f} "
            f"{m['tpr_at_1pct_fpr']:10.4f}   {cm['tp']} / {cm['fp']} / {cm['tn']} / {cm['fn']}"
        )
    for row in results.get("shortcut_ablation", []):
        lines.append(
            f"ablation {row['setting']:9} TPR@1%FPR {row['tpr_at_1pct_fpr']:.4f}  "
            f"precision {row['precision']:.4f}  recall {row['recall']:.4f}"
        )
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Train and evaluate the phishing-URL detector.")
    p.add_argument("--download", action="store_true", help="download the dataset to data/phiusiil.csv if missing")
    p.add_argument("--csv", default=None, help="path to phiusiil.csv (default: data/phiusiil.csv)")
    p.add_argument("--max-rows", type=int, default=None, help="use only the first N rows (quick try)")
    p.add_argument("--out", default=None, help="where to write results JSON (default: reports/results.json)")
    p.add_argument("--bootstrap", type=int, default=200, help="bootstrap resamples for 95%% intervals (0 = off)")
    p.add_argument("--no-ablation", action="store_true", help="skip the https/www shortcut ablation")
    args = p.parse_args(argv)
    if args.download:
        print("dataset:", data.download_dataset(args.csv))
    results = run(args.csv, args.max_rows, args.out, bootstrap=args.bootstrap, ablation=not args.no_ablation)
    print(_summary(results))


if __name__ == "__main__":
    main()
