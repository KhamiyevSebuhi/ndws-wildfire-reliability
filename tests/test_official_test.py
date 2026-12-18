"""Aggregate regression checks and small synthetic maps. No private test files needed."""

import copy
import json

import numpy as np
import pytest

from analysis import official_test as ot


@pytest.fixture(scope="module")
def snapshot():
    return ot.load()


def test_two_ensembles_and_six_matched_pairs(snapshot):
    rows = ot.metrics(snapshot)
    assert len(rows) == 72
    assert set(snapshot["models"]) == {*ot.INDIVIDUAL, ot.TRIO, ot.UNET}
    assert "trio" not in snapshot["models"]  # three-member control was validation only
    for name, ap, new_ap, hits in [(ot.TRIO, .382065069155874, .293754857193492, 30574),
                                   (ot.UNET, .371759091783928, .286818768497991, 30373)]:
        overall = rows[name, "overall"]
        assert (overall["valid"], overall["positive"]) == (6727699, 84331)
        assert overall["ap"] == pytest.approx(ap)
        assert overall["overall_recall_at_1pct"] == pytest.approx(hits / 84331)
        assert rows[name, "new_fire"]["ap"] == pytest.approx(new_ap)
        assert rows[name, "new_fire"]["overall_recall_at_1pct"] == ""
    pairs, stats = ot.paired_tables(ot.summaries(rows))
    assert (len(pairs), len(stats)) == (60, 10)
    assert pairs["ap", "202"]["T2_minus_T0"] < 0
    assert stats["ap"]["positive_deltas"] == 5
    assert stats["recall_1pct"]["positive_deltas"] == 6
    assert stats["ap"]["paired_delta"] == pytest.approx(.005116326007685958)


def test_different_decision_rules_stay_separate(snapshot):
    rows = ot.metrics(snapshot)
    original = snapshot["unet_release"]["all"]
    common = rows[ot.UNET, "overall"]
    assert original["tp"] == 48438 and common["screened_tp"] == 42179
    assert original["auc_pr"] == pytest.approx(common["ap"])
    assert original["threshold"] != common["screened_threshold"]
    cuts = {rows[ot.UNET, g]["screened_threshold"] for g in ot.SUPPORT}
    assert cuts == {.40120038390159607}
    outer = rows[ot.TRIO, "outer_distant_new"]
    assert (outer["screened_tp"], outer["screened_fp"], outer["screened_fn"]) == (0, 67, 7324)
    assert rows[ot.UNET, "outer_distant_new"]["screened_precision"] == 0


def test_populations_mask_unknowns_no_prior_and_strict_distance():
    prev = np.zeros((2, 16, 16), dtype=np.int8)
    prev[0, 0, 0], prev[0, 0, 8] = 1, -1
    y = np.ones_like(prev)
    y[0, 0, 9] = -1
    g = ot.populations(prev, y)
    assert not g["new_fire"][0, 0, [0, 8, 9]].any()
    assert not g["overall"][0, 0, 9]
    assert not g["distant_new"][0, 3, 4]  # exactly five pixels
    assert g["outer_distant_new"][0, 0, 6]
    assert g["distant_new"][0, 8, 8] and not g["outer_distant_new"][0, 8, 8]
    assert g["new_fire"][1].all() and not g["distant_new"][1].any()


def test_ties_and_inclusive_threshold_use_raw_scores():
    s = np.array([.7, .5, .5, .1], dtype=np.float32)
    y = np.array([1, 1, 0, 0])
    r = ot.measure(s, y, dict(threshold=.5, slope=1., intercept=-3.))
    assert (r["fixed_tp"], r["screened_fp"], r["screened_tp"]) == (2, 1, 2)
    assert r["ap"] == pytest.approx((1 + 2/3) / 2)
    assert r["scaled_brier"] != r["raw_brier"]


@pytest.mark.parametrize("change", ["split", "support", "member", "model", "fit", "count",
                                    "reversed", "nan", "missing", "outside", "native"])
def test_reject_bad_records(snapshot, change):
    r = copy.deepcopy(snapshot)
    model = r["models"][ot.TRIO]
    row = model["groups"]["overall"]
    if change == "split":
        r["protocol"]["split"] = "validation"
    elif change == "support":
        r["support"]["overall"][0] = 7500385
    elif change == "member":
        r["members"].reverse()
    elif change == "model":
        del r["models"]["T0_seed101"]
    elif change == "fit":
        model["fit"]["slope"] += .01
    elif change == "count":
        row["fixed_tp"] = 84332
    elif change == "reversed":
        row["screened_tp"] = 0
    elif change == "nan":
        row["scaled_ece"] = float("nan")
    elif change == "missing":
        del row["raw_ece"]
    elif change == "outside":
        row["ap"] = 1.01
    elif change == "native":
        model["fit"]["threshold"] = r["unet_release"]["all"]["threshold"]
    with pytest.raises(ValueError):
        ot.audit(r)


def test_changed_checkpoint_is_rejected(snapshot, tmp_path):
    data = copy.deepcopy(snapshot)
    data["checkpoints"]["hist42"]["checkpoint_sha256"] = "0" * 64
    path = tmp_path / "forged.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot"):
        ot.load(path)


@pytest.mark.parametrize("bad", ["", "NaN", "inf", "-inf", "0.21", "0.2,junk"])
def test_reject_corrupt_csv_values(bad):
    data = f"model,ap\nA,{bad}\n".encode()
    with pytest.raises(ValueError):
        ot.check_table(data, ("model",), {"A": dict(model="A", ap=.2)})


def test_no_implicit_overwrite_or_missing_transfer_partner():
    with pytest.raises(ValueError, match="Duplicate"):
        ot.index_csv(b"model,ap\nA,.1\nA,.2\n", ("model",))
    with pytest.raises(ValueError, match="header"):
        ot.index_csv(b"model,ap,ap\nA,.1,.2\n", ("model",))
    with pytest.raises(ValueError, match="missing"):
        ot.check_table(b"metric,seed\n", ("metric", "seed"), {("ap", "42"): {}})


def test_wrong_archive_fails_before_any_array_read(tmp_path):
    path = tmp_path / "official_test/metrics.zip"
    path.parent.mkdir()
    path.write_bytes(b"not a test export")
    with pytest.raises(ValueError, match="SHA-256"):
        ot.replay(tmp_path)
