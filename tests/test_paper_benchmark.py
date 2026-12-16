"""The paper comparison only reads saved metrics and keeps split labels explicit."""

import csv
import json

import pytest

from src.paper_benchmark import PAPER, comparison_rows, main


def test_table_ii_reference_values():
    assert PAPER["neural_network"] == {"auc_pr": .284, "precision": .336, "recall": .431}
    assert PAPER["persistence"] == {"auc_pr": .115, "precision": .357, "recall": .273}


def test_comparison_uses_saved_split_without_test_fallback(tmp_path):
    run_dir = tmp_path / "runs" / "logreg"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(json.dumps({"val": {
        "auc_pr": .09, "precision": .29, "recall": .18}}))
    rows = comparison_rows(tmp_path / "runs", "val", {"logreg": "logistic_regression"})
    assert rows[0]["our_auc_pr"] == .09
    assert rows[0]["paper_auc_pr"] == .198
    assert rows[0]["split"] == "val"
    with pytest.raises(ValueError, match="no 'test' metrics"):
        comparison_rows(tmp_path / "runs", "test", {"logreg": "logistic_regression"})


def test_cli_writes_separate_csv(tmp_path):
    runs = tmp_path / "runs"
    for name in ("persistence", "logreg", "logreg_nbr",
                 "phase4_unet_focal_fp32_seed42", "phase4_unet_focal_fp32_seed43",
                 "phase4_unet_focal_fp32_seed44"):
        folder = runs / name
        folder.mkdir(parents=True)
        (folder / "metrics.json").write_text(json.dumps({"val": {
            "auc_pr": .1, "precision": .2, "recall": .3}}))
    main(["--runs-dir", str(runs), "--results-dir", str(tmp_path / "results")])
    with (tmp_path / "results" / "huot2022_benchmark_val.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 6
    assert rows[0]["paper_model"] == "persistence"
    assert rows[1]["paper_precision"] == "0.325"
    assert all(row["paper_model"] == "neural_network" for row in rows[3:])
    assert not (tmp_path / "results" / "huot2022_benchmark_test.csv").exists()
