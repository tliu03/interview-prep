"""End-to-end tests on the small made-up fixture (the real dataset is not needed)."""

import json

from urlphish import cli, config, evaluate


def test_pipeline_runs_on_sample_file(tmp_path):
    out = tmp_path / "results.json"
    results = cli.run(config.SAMPLE_CSV, out_path=out)
    assert out.exists()
    assert json.loads(out.read_text()) == results
    assert set(results["models"]) == {"baseline", "main"}
    for m in results["models"].values():
        assert 0.0 <= m["precision"] <= 1.0
        assert 0.0 <= m["recall"] <= 1.0


def test_shortcut_ablation_returns_two_settings(sample_df):
    # tiny data, so we only check the shape of the answer, not the numbers
    train = sample_df.iloc[:45].reset_index(drop=True)
    test = sample_df.iloc[45:].reset_index(drop=True)
    out = evaluate.shortcut_ablation(train, test)
    assert set(out["setting"]) == {"raw", "stripped"}
    assert {"tpr_at_1pct_fpr", "precision", "recall"} <= set(out.columns)


def test_results_contain_confusion_matrix_auc_and_ablation(tmp_path):
    results = cli.run(config.SAMPLE_CSV, out_path=tmp_path / "r.json")
    for m in results["models"].values():
        cm = m["confusion_matrix"]
        assert set(cm) == {"tp", "fp", "tn", "fn"}
        assert 0.0 <= m["roc_auc"] <= 1.0
    assert {r["setting"] for r in results["shortcut_ablation"]} == {"raw", "stripped"}
    assert results["n_fit"] + results["n_val"] + results["n_test"] == results["n_rows_after_dedupe"]


def test_pipeline_splits_never_share_a_domain():
    from urlphish import data, splits

    df = splits.dedupe_urls(data.load_dataset(config.SAMPLE_CSV))
    train, test = splits.grouped_train_test_split(df)
    fit, val = splits.grouped_train_test_split(train, test_size=0.2)
    sets = [set(x["domain"]) for x in (fit, val, test)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])


def test_cli_main_prints_a_table(tmp_path, capsys):
    cli.main(["--csv", str(config.SAMPLE_CSV), "--out", str(tmp_path / "r.json"), "--bootstrap", "0", "--no-ablation"])
    out = capsys.readouterr().out
    assert "baseline" in out and "main" in out and "ROC-AUC" in out
    assert (tmp_path / "r.json").exists()
