"""Regression and independent small examples for the frozen test diagnostics."""

import copy
import json

import numpy as np
import pytest

from analysis import calibration_study as cs
from src.metrics import average_precision


@pytest.fixture(scope="module")
def result():
    return cs.load()


def test_full_record_and_source_support(result):
    assert result["overlap"] == dict(tiles=1689, pairs=1204, components=1090,
                                     largest=14, singletons=773)
    assert json.loads(cs.output_text(result)) == result
    for area in cs.AREAS:
        for stats in result["areas"][area]["models"].values():
            assert len(stats["pr"]) == 501
            assert len(stats["sweep"]) == 402
            assert (stats["n"], stats["positives"]) == cs.source.SUPPORT[area]
            assert stats["scaled"]["brier"] < stats["raw"]["brier"]
            assert stats["scaled"]["ece"] < stats["raw"]["ece"]


def test_raw_band_track_same_pixels_and_empty_bins():
    p = np.array([0., 1/15, .29, .31, 1.])
    y = np.array([0, 0, 1, 0, 1])
    fit = dict(slope=1.8, intercept=-.4, threshold=.30)
    stats, cutoff, mapped = cs.probability(p, y, fit)
    assert cs.check_record(stats, json.loads(json.dumps(stats, allow_nan=False))) > 0
    b = stats["raw"]["bins"]
    assert [b[k]["pixels"] for k in [0, 1, 2, 4, 14]] == [1, 1, 0, 2, 1]
    assert b[2]["scaled_mean_same_pixels"] is None and b[2]["fire_rate"] is None
    assert b[4]["scaled_mean_same_pixels"] == pytest.approx(mapped[2:4].mean())
    np.testing.assert_array_equal(mapped >= cutoff, p >= .30)
    assert np.isfinite(mapped).all()
    assert stats["scaled"]["brier"] == pytest.approx(np.mean((mapped-y)**2))


def test_increasing_map_preserves_cut_and_order():
    s = np.array([0., .12, .30, .40, .40, .62, 1.])
    fit = dict(slope=2., intercept=-.7, threshold=.40)
    transformed = cs.transform(s, fit)
    assert np.all(np.diff(transformed) >= 0)
    assert np.array_equal(s >= .40, transformed >= cs.transform(.4, fit))
    with pytest.raises(ValueError):
        cs.transform(s, dict(fit, slope=-1.))


def test_pr_ties_and_every_threshold_match_direct_counts():
    scores = np.array([.75, .50, .50, .50, .40, .20, 0., 1.])
    fire = np.array([1, 1, 0, 1, 0, 0, 1, 0], bool)
    ap, pr, sweep = cs.curves(scores, fire, .499)
    assert ap == pytest.approx(average_precision(scores, fire), abs=1e-14)
    assert pr == [[1, 1], [3, 2], [4, 4]]
    for t, tp, fp in sweep:
        assert tp == ((scores >= t) & fire).sum()
        assert fp == ((scores >= t) & ~fire).sum()
    assert [.5, 3, 2] in sweep and [.499, 3, 2] in sweep


@pytest.mark.parametrize("value", [True, False])
def test_undefined_pr_raises(value):
    with pytest.raises(ValueError, match="Both labels"):
        cs.curves(np.array([.2, .4]), np.full(2, value), .5)


def test_overlapping_chain_and_isolate():
    big = np.random.default_rng(3).random((12, 8, 36), dtype=np.float32)
    x = np.stack([big[:, :, i:i+8] for i in (0, 4, 8, 24)])
    labels, info = cs.connected(x)
    assert info == dict(tiles=4, pairs=2, components=2, largest=3, singletons=1)
    assert labels[0] == labels[1] == labels[2] != labels[3]
    assert cs.connected(x[[0, 3]])[1]["singletons"] == 2


def test_paired_bootstrap_uses_same_draws_and_pooled_ratios():
    t = np.array([[15, 3, -.02, .30, 1, 2, 3, 8],
                  [60, 8, -.03, .54, 2, 4, 4, 14],
                  [25, 1, -.06, .08, 0, 1, 1, 5]], float)
    inputs = dict.fromkeys(cs.MODELS, t)
    out = cs.paired_intervals(inputs, draws=157, seed=83)
    assert out == cs.paired_intervals(inputs, draws=157, seed=83)
    for gap in out["comparisons"]["four_minus_proximity"].values():
        assert gap == dict(estimate=0., lo=0., hi=0.)
    r = out["comparisons"][cs.MODELS[0]]
    assert r["recall_change"]["estimate"] == pytest.approx((8-3)/12)
    assert r["f1_change"]["estimate"] == pytest.approx(16/(12+27) - 6/(12+7))
    # Independent direct sum on each resample, including repeated groups.
    draws = np.random.default_rng(83).integers(3, size=(157, 3))
    boot = [t[ix, 2].sum()/t[ix, 0].sum() for ix in draws]
    assert r["brier_change"]["lo"] == pytest.approx(np.quantile(boot, .025))
    inputs[cs.MODELS[1]] = t[::-1]
    with pytest.raises(ValueError, match="support"):
        cs.paired_intervals(inputs, draws=157)


def test_unknowns_are_excluded_including_empty_tiles():
    p = np.array([[[.7,.4],[.5,.3]], [[.8,.2],[.1,.8]]])
    y = np.array([[[0,1],[1,-1]], [[-1,-1],[-1,-1]]])
    m, sums = cs.evaluate(p, y, y != -1, dict(slope=1., intercept=0., threshold=.4),
                          np.arange(2))
    assert (m["n"], m["positives"]) == (3, 2)
    assert m["decisions"]["fixed"]["tp"] == 1
    assert m["decisions"]["screened"]["tp"] == 2
    assert np.all(sums[1] == 0)


def test_alert_costs_and_paired_intervals(result):
    overall = result["areas"]["overall"]
    for name, hit, extra in zip(cs.MODELS, (31744,12005), (67642,36187)):
        m = overall["models"][name]["decisions"]
        assert m["fixed"]["fn"] - m["screened"]["fn"] == hit
        assert m["screened"]["fp"] - m["fixed"]["fp"] == extra
        assert m["screened"]["alerts"] - m["fixed"]["alerts"] == hit + extra
        intervals = overall["uncertainty"]["comparisons"][name]
        assert intervals["brier_change"]["hi"] < 0 < intervals["f1_change"]["lo"]
    for diff in overall["uncertainty"]["comparisons"]["four_minus_proximity"].values():
        assert diff["lo"] < 0 < diff["hi"]


@pytest.mark.parametrize("bad", ["row", "nan", "pr", "coverage", "fit", "sample"])
def test_reject_corruption(result, bad):
    d = copy.deepcopy(result)
    model = d["areas"]["overall"]["models"][cs.MODELS[0]]
    if bad == "row":
        model["decisions"]["fixed"]["tp"] += 1
    elif bad == "nan":
        model["raw"]["ece"] = float("nan")
    elif bad == "pr":
        model["pr"][-1][0] -= 1
    elif bad == "coverage":
        model["scaled"]["bins"][0]["pixels"] += 1
    elif bad == "fit":
        model["decisions"]["screened"]["threshold"] = .5
    elif bad == "sample":
        d["areas"]["overall"]["uncertainty"]["valid_draws"] = 9
    with pytest.raises(ValueError):
        cs.audit(d)


def test_archived_vector_figures(result):
    pytest.importorskip("fontTools")
    pytest.importorskip("brotli")
    pytest.importorskip("reportlab")
    from analysis.calibration_figures import render
    pdf = render(result)
    assert pdf.startswith(b"%PDF") and pdf.count(b"/Type /Page\n") == 7
    assert b"/Subtype /Image" not in pdf
    assert pdf == cs.PDF.read_bytes()
