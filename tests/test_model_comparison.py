"""Regression checks for the comparison, using only published aggregates."""

import copy
import json
from statistics import fmean, stdev

import pytest

from analysis import model_comparison as mc


@pytest.fixture(scope="module")
def record():
    return mc.build()


def test_exact_rebuild(record):
    assert record == json.loads(mc.JSON.read_bytes())
    assert record["tiles"] == dict(validation=1877, assessment=625, test=1689)
    assert len(set(record["predictors"])) == 18
    for values in record["scores"].values():
        assert set(values) == set(record["predictors"])
        assert "trio" not in values


def test_split_and_direction(record):
    splits = record["scores"]
    gaps = record["ensemble_ap"]
    assert splits["validation"][mc.UNET]["ap"] == pytest.approx(.3200036270010433)
    assert gaps["assessment"]["overall"][mc.UNET] == pytest.approx(.30840008934301655)
    assert gaps["test"]["overall"][mc.UNET] == pytest.approx(.37175909178392796)
    assert "far_ap" not in splits["validation"][mc.UNET]
    assert gaps["assessment"]["distant_new"]["four_minus_proximity"] > 0
    for region, delta in zip(mc.REGIONS, (.01030597737, .0069360887, -.0110590895)):
        row = gaps["test"][region]
        assert row["four_minus_proximity"] == pytest.approx(delta)
        assert row["four_minus_proximity"] == row[mc.TRIO] - row[mc.UNET]


@pytest.mark.parametrize("metric", mc.MEASURES)
@pytest.mark.parametrize("split", ["validation", "test"])
def test_all_pairs_stay_matched(record, split, metric):
    s = record["scores"][split]
    pairs = record["firecomp_t2_minus_t0"][split][metric]
    assert record["seeds"] == [42, 43, 44, 101, 202, 303]
    assert record["updates"] == 6552
    delta = [s[f"T2_seed{i}"][metric] - s[f"T0_seed{i}"][metric] for i in record["seeds"]]
    assert pairs["delta"] == delta
    assert pairs["mean"] == pytest.approx(pairs["t2_mean"] - pairs["t0_mean"])
    assert pairs["sd"] == stdev(delta)
    assert pairs["wins"] == sum(v > 0 for v in delta)
    for omit, value in enumerate(pairs["leave_one_out"]):
        assert value == fmean(d for j, d in enumerate(delta) if j != omit)


def test_precision_units_and_exception(record):
    t = record["firecomp_t2_minus_t0"]["test"]
    v = record["firecomp_t2_minus_t0"]["validation"]
    assert [v[k]["wins"] for k in mc.MEASURES] == [6, 6, 5]
    assert [t[k]["wins"] for k in mc.MEASURES] == [5, 5, 6]
    assert t["ap"]["delta"][record["seeds"].index(202)] == pytest.approx(-.000895335956)
    assert t["ap"]["mean"] == pytest.approx(.005116326007686)
    assert 100 * t["recall_1pct"]["mean"] == pytest.approx(.583415351413)
    assert min(t["ap"]["leave_one_out"]) == pytest.approx(.004130741387)
    assert max(t["ap"]["leave_one_out"]) == pytest.approx(.0063186584)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), False, 1.1, -.001])
def test_bad_seed_errors(record, bad):
    scores = copy.deepcopy(record["scores"]["test"])
    scores["T2_seed42"]["ap"] = bad
    with pytest.raises(ValueError, match="Invalid ap"):
        mc.paired(scores, "ap")


def test_changed_validation_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "OUT", tmp_path)
    (tmp_path / "fp32.csv").write_text("model,ap\nX,0.0\n")
    with pytest.raises(ValueError, match="Changed input"):
        mc.archived("fp32.csv")


def test_vector_output(record):
    pytest.importorskip("fontTools")
    pytest.importorskip("brotli")
    pytest.importorskip("reportlab")
    from analysis.comparison_figures import render, scale

    with pytest.raises(ValueError, match="outside"):
        scale(.55, .2, .4, 50, 850)
    assert scale(.25, 0, 1, 100, 0) == 75
    pdf = render(record)
    assert pdf.startswith(b"%PDF")
    assert pdf.count(b"/Type /Page\n") == 5
    assert b"/Subtype /Image" not in pdf
    assert pdf == mc.PDF.read_bytes()
