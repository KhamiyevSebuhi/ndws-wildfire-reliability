"""Protocol checks using synthetic inputs and the published aggregate tables."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from analysis.evaluation import read_alerts, verify_checkpoint, verify_metrics
from analysis.overlap import matched_counts, matched_windows
from analysis.spatial import fit_groups, paired_summary, regions, transform
from src.constants import N_CHANNELS


def test_archived_threshold_counts_are_consistent():
    row = dict(tp=2, fp=1, fn=1, tn=2, n_valid=6, threshold=.31, auc_pr=.7,
               pos_rate=.5, recall=2/3, precision=2/3, f1=2/3, iou=.5)
    assert verify_metrics(row) == (6, 3)
    for key, invalid in (("n_valid", 7), ("recall", 1), ("tp", -1), ("auc_pr", float("nan"))):
        with pytest.raises(ValueError):
            verify_metrics({**row, key: invalid})


def test_reject_wrong_partition_and_epoch():
    rows = [{"epoch": i, "val": {"selection_ap_new": 1 / i}} for i in range(1, 31)]
    metrics = dict(holdout_tiles=[1, 3], history=rows, best_new_epoch=1,
                   holdout_ap_new={"selected_by_ap_new": .4})
    assert verify_checkpoint(metrics, [1, 3]) == .4
    with pytest.raises(ValueError, match="partition"):
        verify_checkpoint(metrics, [3, 1])
    with pytest.raises(ValueError, match="checkpoint"):
        verify_checkpoint({**metrics, "best_new_epoch": 2}, [1, 3])


def test_holdout_log_must_match_model_ap_and_support():
    text = ("abc: AP-new=0.2500 F1-new=0.3 | top 1%: 500/24431 alerts correct\n"
            "Global top 1%: 610/24431 alerts on tiles with no observed new fire")
    assert read_alerts(text, "abc", .25)["alerts_on_zero_growth_tiles"] == 610
    for modified in (text.replace("610/24431", "610/24430"), text.replace(".2500", ".2520")):
        with pytest.raises(ValueError):
            read_alerts(modified, "abc", .25)


def test_repeated_windows_use_same_pixels_only_once_per_component():
    raw = np.random.default_rng(9).normal(size=(N_CHANNELS, 8, 13)).astype(np.float32)
    x = np.stack([raw[:, :, j:j+8] for j in (0, 2, 3, 5)])
    cases = matched_windows(x, [0, 1, 2], [0, 0, 0, 0])
    assert len(cases) == 1
    left, right, changed, _ = cases[0]
    assert left[0] != 3 and right[0] != 3
    y = np.ones((4, 8, 8))
    previous = np.zeros_like(y)
    scores = np.zeros_like(y)
    scores[:, 2:6, 2:6] = .5
    r = matched_counts(cases, previous, y, scores, .5)[0]
    assert r[0] == r[1] == r[2] == int(changed.sum()) > 0
    assert sum(r[3:]) == 0
    previous.fill(-1)
    assert matched_counts(cases, previous, y, scores, .5).sum() == 0
    y[left] = 0
    with pytest.raises(ValueError, match="labels differ"):
        matched_counts(cases, previous, y, scores, .5)


def test_group_fit_is_monotone_and_sparse_groups_fall_back():
    p = np.repeat([.2, .7], 10)
    y = np.array([1] + [0]*9 + [1]*4 + [0]*6)
    groups = {"common": np.ones(20, bool), "sparse": np.arange(20) == 0}
    params = fit_groups(p, y, groups, min_count=3)
    assert set(params) == {"pooled", "common"}
    fit = transform(p, {"sparse": groups["sparse"]}, params)
    np.testing.assert_allclose(fit[[0, -1]], [.1, .4], atol=1e-6)
    assert np.all(np.diff(fit) >= 0)


def test_input_groups_exclude_unknown_and_no_fire_distance():
    prev = np.zeros((2, 16, 16))
    prev[0, 0, 0] = 1
    prev[0, 1, 0] = -1
    groups, _ = regions(prev)
    assigned = np.sum(list(groups.values()), axis=0)
    assert np.array_equal(assigned[0], prev[0] != -1)
    assert not assigned[1].any()
    assert groups["outside/near"][0, 1, 1]
    assert groups["outside/middle"][0, 0, 5]
    assert groups["center/far"][0, 6, 6]


def test_component_interval_is_paired():
    counts = np.array([[20, 10, 7, 4, 3, 3], [30, 20, 14, 8, 3, 3]], dtype=float)
    report = paired_summary(counts)
    assert report["gap_interval"] == pytest.approx([.3, .3])
    assert report["gap"] == pytest.approx(.3)
    with pytest.raises(ValueError):
        paired_summary(counts * 0)


def test_stored_benchmark_can_be_audited_without_data_or_git_history():
    out = Path(__file__).resolve().parents[1] / "results/reliability/study"
    values = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
    bench = values["historical_test"]
    for region in ("all", "new"):
        support = verify_metrics(bench["auxiliary_seed42"][region])
        records = [s[region] for s in bench["attention_seeds"]]
        assert len(records) == 3
        assert all(verify_metrics(r) == support for r in records)
        for key, average in bench["attention_mean"][region].items():
            assert average == pytest.approx(np.mean([r[key] for r in records]))


def test_published_budgets_and_pairing_match_across_methods():
    out = Path(__file__).resolve().parents[1] / "results/reliability/study"
    s = json.loads((out / "spatial.json").read_text(encoding="utf-8"))
    with (out / "budget.csv").open(encoding="utf-8") as stream:
        rows = {(r["run_id"], float(r["budget"]), r["group"]): r for r in csv.DictReader(stream)}
    assert len(rows) == 56
    for run, results in s["calibration"].items():
        assert s["matched"][run]["fires"] == s["matched"]["logreg_nbr"]["fires"]
        for pct in (1, 2):
            key = f"top_{pct}pct"
            for region, values in results["pooled"][key].items():
                raw = rows[run, pct / 100, region]
                assert values["tp"] == pytest.approx(float(raw["tp"]))
                assert values["fp"] == pytest.approx(float(raw["fp"]))
            for method in ("pooled", "spatial", "outer_far_reserve"):
                data = results[method][key]
                total = data["overall"]["alerts"]
                assert total == pytest.approx(2504914 * pct / 100)
                for stat in ("alerts", "tp", "fp"):
                    assert data["new_fire"][stat] == pytest.approx(
                        data["location/center"][stat] + data["location/outside"][stat])
            reserve = results["outer_far_reserve"]
            actual = reserve[key]["location/outside/over_5px"]["alerts"]
            assert actual + 1e-7 >= reserve["share"] * total
