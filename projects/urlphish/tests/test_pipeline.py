"""Day 5-6. End-to-end smoke tests. FAIL until every module is implemented."""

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
