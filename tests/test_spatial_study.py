"""Unit examples, source reconciliation and graphic checks for the official test."""

import copy
import json

import numpy as np
import pytest

from analysis import spatial_study as s
from analysis.strata import _spatial_masks


@pytest.fixture(scope="module")
def study():
    return s.load()


def test_source_partitions_and_zero_support(study):
    assert json.loads(s.cs.output_text(study)) == study
    counts = study["coverage"]
    assert len(counts) == 27
    for key, hits in (("new_fire", [20468, 21140]), ("location/center", [18657, 18638]),
                      ("location/outside", [1811, 2502]), ("distance/over_5px", [5815, 4393])):
        assert [counts[key]["models"][k]["tp"] for k in s.MODELS] == hits
    far = counts["location/outside/over_5px"]
    assert far["positives"] == 7324
    for i, key in enumerate(s.MODELS):
        assert s.rates(far, key)["recall"] == 0
        assert s.rates(far, key)["precision"] == (None, 0.)[i]
        assert s.rates(counts["distance/no_fire_tile"], key)["recall"] is None
        assert counts["wind/missing"]["models"][key]["recall_ci"] is None


def test_unknown_masks_distance_boundaries_and_empty_tiles():
    prev = np.zeros((2, 16, 16), dtype=np.float32)
    y = np.ones_like(prev, dtype=np.int8)
    prev[0, 6, 6] = 1
    prev[0, 3, 0] = -1
    y[0, 5, 6] = -1
    masks = _spatial_masks(prev, y)
    for k in s.FEATURES:
        for level in s.LEVELS:
            masks[k+"/"+level] = np.full_like(y, level == "low", dtype=bool)
    d = dict(s.groups(masks, prev, y))
    assert d["new_fire"].sum() == 509
    assert d["distance/adjacent"][0, 7, 7]
    assert d["distance/to_5px"][0, 9, 10]
    assert d["distance/over_5px"][0, 10, 10]
    assert d["distance/no_fire_tile"][1].all()
    assert d["location/center"][0, 4, 4] and d["location/outside"][0, 3, 4]
    assert np.array_equal(sum(d[k].astype(int) for k in s.BANDS), d["new_fire"])
    alerts = {k: y == 1 for k in s.MODELS}
    counts = s.coverage(masks, prev, y, alerts, np.array([0, 1]), draws=80)
    assert counts["distance/no_fire_tile"]["positives"] == 256
    assert counts["distance/adjacent"]["recall_gap_ci"] == [0., 0.]
    assert counts["new_fire"]["models"][s.MODELS[0]]["recall_ci"] == [1., 1.]


def test_depth_and_grid_pool_counts_at_exact_edges():
    y = np.zeros((2, 64, 64), dtype=np.int8)
    prev = y.copy()
    for pt in [(0, 0), (1, 62), (4, 15), (15, 28), (16, 16), (47, 47), (31, 32)]:
        y[0, *pt] = 1
    y[1, 0, 0] = 1
    prev[1, 0, 0] = -1
    y[1, 55, 2] = -1
    alerts = {s.MODELS[0]: y == 1, s.MODELS[1]: np.zeros_like(y, bool)}
    out = s.positions(y, prev, alerts)
    assert out["rings"]["positives"] == [2, 0, 1, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 1]
    grid = np.array(out["grid"]["positives"])
    assert grid[2:6, 2:6].sum() == 3 and grid.sum() == 7
    assert out["grid"]["positives"] == out["grid"][s.MODELS[0]]
    assert np.sum(out["grid"][s.MODELS[1]]) == 0


def test_paired_windows_two_directions_and_negative_labels():
    # One positive for each paired outcome and a negative per pair.
    prev = np.zeros((4, 1, 5), dtype=np.int8)
    target = np.ones_like(prev)
    target[:, :, 4] = 0
    center = np.array([[True, True, False, False, False]])
    pairs = [((a, slice(None), slice(None)), (a+1, slice(None), slice(None)),
              np.ones_like(center), center) for a in (0, 2)]
    decisions = np.array([[1, 1, 1, 0, 1], [1, 0, 0, 0, 0]]*2, dtype=bool)[:, None]
    alerts = {k: decisions for k in s.MODELS}
    r = s.paired_views(pairs, prev, target, alerts, draws=99)
    assert r["positive_pairs"] == 2 and r["positives"] == 8
    for m in r["models"].values():
        assert [m[f] for f in ("both", "center_only", "outer_only", "neither")] == [2]*4
        assert (m["center_fp"], m["outer_fp"]) == (0, 2)
        assert m["gap_ci"] == [0., 0.]
    target[1, 0, 0] = -1
    with pytest.raises(ValueError, match="labels differ"):
        s.paired_views(pairs, prev, target, alerts)


def test_joint_bootstrap_vs_direct_indexing():
    x = np.array([[1, 3], [4, 7], [2, 11], [0, 15]])
    a = np.vstack(list(s.resample(x, draws=391, seed=5)))
    rng = np.random.default_rng(5)
    b = x[rng.integers(4, size=(391, 4))].sum(axis=1)
    np.testing.assert_array_equal(a, b)
    assert s.interval(np.array([])) is None
    with pytest.raises(ValueError):
        list(s.resample(x[:1]))


def test_matched_effect_and_budget_tradeoff(study):
    matched = study["matched"]
    assert [matched[k] for k in ("pairs", "positive_pairs", "eligible", "positives")] == [
        292, 98, 151424, 2691]
    assert matched["gap_difference_ci"][1] < 0
    for k in s.MODELS:
        assert matched["models"][k]["gap_ci"][0] > 0
        b = {(r["budget"], r["reserve"], r["group"]): r for r in study["budgets"][k]}
        for rate in (.01, .02):
            for key in ("overall", "new_fire", "location/outside/over_5px"):
                delta = b[rate, .10, key]["tp"] - b[rate, 0., key]["tp"]
                assert (delta > 0) if key.startswith("location") else (delta < 0)


@pytest.mark.parametrize("field", ["center", "depth", "heatmap", "pairs", "terciles", "hits",
                                   "budget", "threshold", "sample", "empty", "ci"])
def test_reject_changed_records(study, field):
    d = copy.deepcopy(study)
    key = s.MODELS[0]
    if field == "center":
        d["coverage"]["location/center"]["positives"] += 1
    elif field == "depth":
        d["positions"]["rings"][key][8] += 1
    elif field == "heatmap":
        d["positions"]["grid"]["positives"][4][4] -= 1
    elif field == "pairs":
        d["matched"]["models"][key]["both"] -= 1
    elif field == "terciles":
        d["terciles"]["wind"]["lower"] = 0.
    elif field == "hits":
        d["budgets"][key][0]["tp"] = float("nan")
    elif field == "budget":
        d["budgets"][key][0]["alerts"] -= .01
    elif field == "threshold":
        d["thresholds"][key] = .5
    elif field == "sample":
        d["overlap"]["pairs"] -= 1
    elif field == "empty":
        d["coverage"]["wind/missing"]["models"][key]["recall_ci"] = [0., 0.]
    elif field == "ci":
        d["coverage"]["wind/low"]["models"][key]["recall_ci"] = [.35, .3]
    with pytest.raises(ValueError):
        s.audit(d)


def test_vector_pages(study):
    pytest.importorskip("fontTools")
    pytest.importorskip("brotli")
    pytest.importorskip("reportlab")
    from analysis.spatial_figures import render
    pdf = render(study)
    assert pdf.count(b"/Type /Page\n") == 7 and b"/Subtype /Image" not in pdf
    assert pdf == s.PDF.read_bytes()
