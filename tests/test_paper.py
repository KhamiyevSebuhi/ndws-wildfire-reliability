"""Regression checks for the official-test edition of the IEEE paper."""

import copy
import json
import re

import numpy as np
import pytest

from analysis import paper
from src.metrics import average_precision


@pytest.fixture(scope="module")
def evidence():
    return paper.evidence()


def test_binary_persistence_ap_and_counts():
    tn, fp, fn, tp = paper.PERSISTENCE
    assert (tn+fp+fn+tp, tp+fn) == paper.src.SUPPORT["overall"]
    b = paper.control()
    assert b["ap"] == pytest.approx(0.10654796377303914)
    assert b["f1"] == pytest.approx(0.30932562361325894)
    assert b["new_ap"] == 60758/6589342
    with pytest.raises(ValueError):
        paper.control((tn, fp, fn, tp+1))


def test_two_level_formula_with_ties(monkeypatch):
    values = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    fire = np.array([0, 0, 0, 1, 0, 0, 1, 1], dtype=bool)
    monkeypatch.setitem(paper.src.SUPPORT, "overall", (8, 3))
    assert paper.control((3, 2, 1, 2))["ap"] == pytest.approx(average_precision(values, fire))


def test_printed_tables(evidence):
    generated = paper.tables(evidence)
    assert (paper.REPORT/paper.TEX).read_text(encoding="utf8") == generated
    tex = (paper.REPORT/"report.tex").read_text(encoding="utf8")
    labels = re.findall(r"\\newcommand\{(\\rows[A-Za-z]+)\}", generated)
    assert len(set(labels)) == len(labels) == tex.count(r"\begin{table}") == 19
    assert all(tex.count(key) == 1 for key in labels)
    assert sum(" & " in row for row in generated.splitlines()) == 120
    assert "0.38207 & 0.29375 & 36.25" in generated
    assert "Four models & 2 & Floor & 587 & 44,086" in generated
    assert r"\rowsBudget" in tex
    assert tex.count(r"\begin{figure*}") == 6
    assert "/tree/v1.0-final" in tex
    assert all(r"\ref{"+label+"}" in tex for label in re.findall(r"\\label\{((?:tab|fig):[^}]+)\}", tex))


@pytest.mark.parametrize("group", ["baseline", "ranking", "calibration", "paired", "reserve",
                                   "position", "context", "huot", "padding", "training", "checks", "transformer", "offcenter"])
def test_detect_changed_measurements(evidence, group):
    d = copy.deepcopy(evidence)
    if group == "baseline":
        d["runs"]["logreg", "overall"]["ap"] = ".5"
    elif group == "ranking":
        d["comparison"]["scores"]["test"][paper.FOUR]["new_ap"] = .99
    elif group == "calibration":
        d["calibration"]["models"][paper.PROX]["scaled"]["brier"] = .5
    elif group == "paired":
        d["spatial"]["matched"]["models"][paper.FOUR]["both"] -= 1
    elif group == "position":
        d["position"]["models"]["all_targets"]["overall"] += .01
    elif group == "huot":
        d["huot"]["scores"][paper.PROX]["auc_pr"] += .01
    elif group == "padding":
        d["padding"][paper.FOUR]["test"]["modes"]["reflect"]["equal_alerts"]["outer_tp"] += 50
    elif group == "offcenter":
        d["offcenter"]["windows"]["unet"]["test"]["shift"]["ap"]["crop"] += .01
    elif group == "transformer":
        d["transformer"]["test"]["shift"]["equal_alerts"]["outer_tp"] += 50
    elif group == "checks":
        d["checks"]["retrained"]["test"]["crop"]["repeat"]["ap"] += .01
    elif group == "training":
        d["training"]["test"]["crop"]["equal_alerts"]["center_tp"] += 50
    elif group == "context":
        d["context"][paper.FOUR]["test"]["conditions"]["shared_only"]["outer_tp"] += 50
    else:
        d["spatial"]["budgets"][paper.PROX][-1]["tp"] += 1
    assert paper.tables(d) != paper.tables(evidence)


def test_equal_information_keeps_the_gap_and_a_canvas_closes_it(evidence):
    """The two statements that the position section of the paper rests on."""
    for model, d in ((m, d) for m, splits in evidence["context"].items() for d in splits.values()):
        # The four-model intervals are wider on the canvas, and none favors the central view by 3 points.
        lowest = -.03 if model == paper.PROX else -.06
        c = d["conditions"]
        assert c["released"]["gap_ci"][0] > .2 and c["shared_only"]["gap_ci"][0] > .2
        lo, hi = c["shared_only"]["change_from_released_ci"]
        assert lo < 0 < hi
        for key in ("released_canvas", "shared_canvas"):
            assert lowest < c[key]["gap_ci"][0] <= c[key]["gap_ci"][1] < .03
        # Identical content and pooling alignment: the middle of the frame wins.
        hits = [q["tp"] for q in d["placement"]["offsets"]]
        assert hits[4] > 1.4*max(hits[:4]+hits[5:])
        # Not a floor effect: the gap also stays closed at the original number of alerts.
        for key in ("released_canvas", "shared_canvas"):
            lo, hi = d["equal_alerts"][key]["gap_ci"]
            assert lowest < lo <= hi < .03
    assert set(evidence["position"]["cross_split_links"].values()) == {0}


def test_replacing_zero_padding_nearly_closes_the_gap(evidence):
    tex = " ".join((paper.REPORT / "report.tex").read_text(encoding="utf8").split())
    gaps = {}
    for model, splits in evidence["padding"].items():
        for split, d in splits.items():
            for mode, m in d["modes"].items():
                a = m["equal_alerts"]
                gaps[model, split, mode] = 100*(a["center_tp"]-a["outer_tp"])/d["positives"]
    changed = [g for (_, _, mode), g in gaps.items() if mode != "zeros"]
    assert min(g for (_, _, mode), g in gaps.items() if mode == "zeros") > 24 and max(changed) < 2.5
    p, f = ([gaps[m, "test", k] for k in ("zeros", "replicate", "reflect")] for m in (paper.PROX, paper.FOUR))
    val = [g for (_, split, mode), g in gaps.items() if split == "val" and mode != "zeros"]
    for text in (f"from {p[0]:.2f} to {p[1]:.2f} points for proximity and from {f[0]:.2f} to {f[1]:.2f}",
                 f"mirroring gives {p[2]:.2f} and {f[2]:.2f}",
                 f"remaining gaps are {min(val):.2f} to {max(val):.2f} points"):
        assert text in tex, text


def test_training_without_a_frame_closes_the_gap_at_a_cost(evidence):
    tex = " ".join((paper.REPORT / "report.tex").read_text(encoding="utf8").split())
    test = evidence["training"]["test"]
    views = {k: [100*m["matched"][v]/m["matched"]["positives"] for v in ("center_tp", "outer_tp")]
             for k, m in test.items()}
    ap = {k: [m["matched"][v] for v in ("center_ap", "outer_ap")] for k, m in test.items()}
    for text in ("{:.2f}\\% recall in the central view and {:.2f}\\%".format(*views["tile"]),
                 "shift arm reaches {:.2f}\\% and {:.2f}\\%".format(*views["shift"]),
                 "crop arm {:.2f}\\% and {:.2f}\\%".format(*views["crop"]),
                 f"from {test['tile']['ap']:.3f} to {test['shift']['ap']:.3f} with shifts and {test['crop']['ap']:.3f}",
                 "control reaches {:.3f} AP in the central view and {:.3f}".format(*ap["tile"]),
                 "between {:.3f} and {:.3f} in both".format(min(ap["shift"]+ap["crop"]), max(ap["shift"]+ap["crop"])),
                 f"is {test['tile']['outer_new_ap']:.3f} for the control and {test['shift']['outer_new_ap']:.3f}"):
        assert text in tex, text
    assert round(test["shift"]["outer_new_ap"], 3) == round(test["crop"]["outer_new_ap"], 3)
    assert round(test["shift"]["new_ap"], 3) == round(test["crop"]["new_ap"], 3) == .146
    equal = {k: [100*m["equal_alerts"][v]/2691 for v in ("center_tp", "outer_tp")] for k, m in test.items()}
    for text in ("shift arm detects {:.2f}\\% and {:.2f}\\%".format(*equal["shift"]),
                 "crop arm {:.2f}\\% and {:.2f}\\%, so".format(*equal["crop"]),
                 "recall averaged over the views is {:.1f}\\% for the control, {:.1f}\\% for shifts and {:.1f}\\% for crops".format(
                     *(sum(equal[k])/2 for k in ("tile", "shift", "crop")))):
        assert text in tex, text
    record = evidence["checks"]["retrained"]
    t, v = record["test"], evidence["training"]["val"]
    flips = {k: 100*m["equal"]["one_view"]/m["equal"]["either_view"] for k, m in t.items()}
    recall = {k: 100*m["equal"]["hits"]/m["equal"]["positives"] for k, m in t.items()}
    outside = {k: 100*(m["equal"]["hits"]-m["equal"]["center_hits"])
               / (m["equal"]["positives"]-m["equal"]["center_positives"]) for k, m in t.items()}
    mean = {k: 50*sum(m["equal_alerts"][x] for x in ("center_tp", "outer_tp"))/4160 for k, m in v.items()}
    exposure = evidence["checks"]["exposure"]
    ci = t["shift"]["ap_change_ci"]
    for text in ("control detects in either view at equal alerts, {tile:.1f}\\%".format(**flips),
                 "against {shift:.1f}\\% for shifts and {crop:.1f}\\% for crops.".format(**flips),
                 "falls from {tile:.1f}\\% to {shift:.1f}\\% and {crop:.1f}\\% (Table".format(**recall),
                 "rises from {tile:.1f}\\% to {shift:.1f}\\% and {crop:.1f}\\%.".format(**outside),
                 "falls from {tile:.1f}\\% to {shift:.1f}\\% and {crop:.1f}\\%.".format(**mean),
                 "a factor of {:.1f} for shifts and {:.1f} for crops, against {:,.0f}".format(
                     *(exposure[k]["ratio"] for k in ("shift", "crop", "tile"))),
                 "$-{:.3f}$ to $-{:.3f}$ in the central view and $-{:.3f}$ to {:.3f} in the outer".format(
                     *map(abs, ci["center"]+ci["outer"]))):
        assert text in tex, text
    for arm in ("shift", "crop"):
        m = t[arm]
        # The padding change hurts only the network with a fixed frame, and a fixed map restores part of the loss.
        assert abs(m["repeat"]["ap"]-m["scores"]["ap"]) < .002
        lost = [t["tile"]["scores"][k]-m["scores"][k] for k in ("ap", "new_ap")]
        back = [m["prior"][k]-m["scores"][k] for k in ("ap", "new_ap")]
        assert 1/3 < back[0]/lost[0] < .4 and .5 < back[1]/lost[1] < .6
    assert t["tile"]["scores"]["ap"]-t["tile"]["repeat"]["ap"] > .1
    assert abs(t["tile"]["prior"]["ap"]-t["tile"]["scores"]["ap"]) < .002
    for model, gap in ((paper.PROX, "31.8 points for proximity"), (paper.FOUR, "25.2 for the four-model")):
        d = evidence["checks"]["released"][model]
        assert gap.startswith(f"{100*d['pairs']['gap_without_top_ten']:.1f} ") and gap in tex
        assert d["pairs"]["reversed"] == 2 and d["pairs"]["total"] == 98
        c = d["calibrated"]
        assert "{:.2f}\\% ".format(100*c["center"]) in tex and "{:.2f}\\% ".format(100*c["outer"]) in tex
    single = paper.training.load()["single"]["test"]
    for name, m in single.items():
        gap = (m["matched"]["center_tp"]-m["matched"]["outer_tp"])/2691
        assert gap > .2 if name.startswith("tile") else abs(gap) < .01


def test_crops_but_not_shifts_close_the_gap_of_a_transformer():
    tex = " ".join((paper.REPORT / "report.tex").read_text(encoding="utf8").split())
    d = paper.transformer.load()
    test, val, checks = d["ensembles"]["test"], d["ensembles"]["val"], d["checks"]["test"]

    def gap(m):
        return 100*(m["equal_alerts"]["center_tp"]-m["equal_alerts"]["outer_tp"])/m["matched"]["positives"]
    single = {arm: [gap(d["single"]["test"][f"{arm}_{s}"]) for s in (43, 44, 45)] for arm in ("shift", "crop")}
    row = {k: m["equal"] for k, m in checks.items()}
    recall = [100*row[k]["hits"]/row[k]["positives"] for k in ("tile", "shift", "crop")]
    ap = [test[k]["ap"] for k in ("tile", "shift", "crop")]
    center, outer = ([checks[k]["scores"][v] for k in ("tile", "shift", "crop")] for v in ("center_ap", "outer_ap"))
    for text in ("with {:.2f}\\% recall in the central view and {:.2f}\\% in the outer view (Table".format(
                     *(100*test["tile"]["equal_alerts"][k]/2691 for k in ("center_tp", "outer_tp"))),
                 f"from {gap(test['tile']):.2f} to {gap(test['shift']):.2f} points but do not close it",
                 "across seeds, from {:.2f} to {:.2f} points".format(min(single["shift"]), max(single["shift"])),
                 "between $-{:.2f}$ and {:.2f} points".format(-min(single["crop"]), max(single["crop"])),
                 "falls from {:.3f} to {:.3f} with shifts and {:.3f} with crops, and new-fire".format(*ap),
                 "falls from {:.1f}\\% to {:.1f}\\% and {:.1f}\\%. Central".format(*recall),
                 "falls from {:.3f} to {:.3f} and {:.3f}, and both".format(*center),
                 "rises from {:.3f} to {:.3f} and {:.3f}, but both".format(*outer),
                 f"from {checks['tile']['scores']['ap']:.3f} to {checks['tile']['repeat']['ap']:.3f} and change",
                 f"shifts reach {checks['shift']['prior']['ap']:.3f} AP and crops {checks['crop']['prior']['ap']:.3f}, "
                 f"while the control rises to {checks['tile']['prior']['ap']:.3f}"):
        assert text in tex, text
    assert test["shift"]["equal_alerts"]["gap_ci"][0] > 0 > test["crop"]["equal_alerts"]["gap_ci"][0]
    assert test["crop"]["equal_alerts"]["gap_ci"][1] > 0 > val["crop"]["equal_alerts"]["gap_ci"][1]
    for arm in ("shift", "crop"):
        m = checks[arm]
        assert m["ap_change_ci"]["center"][1] < 0 and m["ap_change_ci"]["outer"][0] < 0 < m["ap_change_ci"]["outer"][1]
        assert abs(m["repeat"]["ap"]-m["scores"]["ap"]) < .006


def test_the_order_of_the_networks_reverses_away_from_the_center(evidence):
    tex = " ".join((paper.REPORT / "report.tex").read_text(encoding="utf8").split())
    d = evidence["offcenter"]
    for kind in ("unet", "segformer"):
        for split in ("val", "test"):
            for arm in ("shift", "crop"):
                for key, m in d["windows"][kind][split].items():
                    low, high = m["ap_change_ci"][arm]
                    if key == "tile":
                        assert high < 0
                    elif (kind, split, key) == ("segformer", "val", "away"):
                        assert low < 0 < high and m["ap"][arm] > m["ap"]["tile"]
                    else:
                        assert low > 0 and m["new_ap_change_ci"][arm][0] > 0
        m = d["supervision"][kind]["test"]["fewer"]
        assert f"gap of {100*(m['center']-m['outer']):.2f} points" in tex
        ap = d["windows"][kind]["test"]["tile"]["ap"]
        assert ap["tile"]-ap["fewer"] < .01 < ap["tile"]-ap["crop"]
    u, s = (d["windows"][k]["test"] for k in ("unet", "segformer"))
    for text in ("reach {shift:.3f} and {crop:.3f} AP against {tile:.3f} for full tiles".format(**u["shift"]["ap"]),
                 "SegFormers {shift:.3f} and {crop:.3f} against {tile:.3f}.".format(**s["shift"]["ap"]),
                 "smaller for the U-Net, {shift:.3f} and {crop:.3f} against {tile:.3f},".format(**u["quarter"]["ap"]),
                 "similar for SegFormer, {shift:.3f} and {crop:.3f} against {tile:.3f}.".format(**s["quarter"]["ap"]),
                 "reaches {fewer:.3f}, between full tiles ({tile:.3f}) and crops ({crop:.3f})".format(**s["away"]["ap"]),
                 "scores {crop:.2f} when trained on crops and {tile:.2f} on full tiles".format(**u["shift"]["ap"])):
        assert text in tex, text
    assert u["away"]["tiles"] == s["away"]["tiles"] == 61


def test_averaging_and_todays_fire_numbers_typed_in_the_text(evidence):
    tex = " ".join((paper.REPORT / "report.tex").read_text(encoding="utf8").split())
    average, today = evidence["average"]["test"], evidence["today"]
    windows = evidence["offcenter"]["windows"]
    for kind in ("unet", "segformer"):
        m = average["average"][kind]
        a, crop = m["tile"]["tile"], windows[kind]["test"]["tile"]["ap"]["crop"]
        assert abs(a["ap"]-crop) < .01 and f"{a['ap']:.3f} AP with a gap of ${100*(a['center']-a['outer']):.2f}$" in tex
        assert a["center"] < a["outer"]
        v = evidence["average"]["val"]["average"][kind]["tile"]["tile"]
        assert f"{100*(v['outer']-v['center']):.2f}" in tex and v["gap_ci"][1] < 0
        near, s = average["distance"]["shift"]["ap"], windows[kind]["test"]["shift"]["ap"]
        assert s["tile"] < near < s["crop"] and "Distance alone gives {:.3f}".format(near) in tex
        for split in ("test", "val"):
            row = today[split][kind]
            for key in ("today", "today32"):
                assert all(row[key]["ap_change_ci"][arm][1] > 0 for arm in ("shift", "crop"))
            assert row["today"]["new_ap_change_ci"]["crop"][0] > 0
    assert "networks to {:.3f} and {:.3f}.".format(*(average["average"][k]["shift"]["tile"]["ap"] for k in ("unet", "segformer"))) in tex
    u, s = today["test"]["unet"], today["test"]["segformer"]
    assert u["today"]["ap_change_ci"]["crop"][0] > 0 > s["today"]["ap_change_ci"]["crop"][0]
    assert "{crop:.3f} AP against {tile:.3f}, a clear".format(**u["today"]["ap"]) in tex
    assert "({crop:.3f} and {tile:.3f})".format(**u["today32"]["ap"]) in tex
    assert "({crop:.3f} against {tile:.3f})".format(**s["today32"]["ap"]) in tex
    # The record divides by the 1,645 tiles whose target at the centroid is known, the text by all 1,689.
    assert abs(today["test"]["centroid_burns"]-277/1645) < 1e-9 and "tomorrow in 277 of 1,689 test tiles (16\\%)" in tex
    assert "keep {:.3f} and {:.3f} when averaged".format(*(average["average"][k]["tile"]["crop"]["ap"] for k in ("unet", "segformer"))) in tex
    assert "({:.3f} against {:.3f})".format(average["average"]["segformer"]["away"]["tile"]["ap"], windows["segformer"]["test"]["away"]["ap"]["crop"]) in tex
    assert "exceed it ({:.3f} against {:.3f})".format(u["today"]["ap"]["tile"], u["today"]["distance"]["ap"]) in tex
    assert "gives {ap:.3f} AP and {new_ap:.3f} AP-new".format(**average["distance"]["tile"]) in tex


def test_dependence_numbers_typed_in_the_text(evidence):
    tex = " ".join((paper.REPORT / "report.tex").read_text(encoding="utf8").split())
    d = evidence["dependence"]
    a, b = (d["matched"][k]["terrain"] for k in (paper.PROX, paper.FOUR))
    assert a["units"] == b["units"] == 32 and round(100*a["largest_share"]) == 30
    assert "gaps of {:.1f} to {:.1f} points for proximity and {:.1f} to {:.1f} for the four".format(
        *(100*x for x in a["gap_ci"]+b["gap_ci"])) in tex
    rank = [d["ranking"][k]["groups"] for k in ("ap", "new_ap", "distant_ap")]
    assert "$-{:.3f}$ to {:.3f} over all pixels and $-{:.3f}$ to {:.3f} over".format(*map(abs, rank[0]+rank[1])) in tex
    assert f"runs from $-{-rank[2][0]:.3f}$ to about zero" in tex and abs(rank[2][1]) < 5e-4
    far = d["away"]
    assert (far["tiles"], far["clusters"], round(100*far["largest_share"])) == (61, 12, 58)
    assert "intervals to {:.3f} to {:.3f} for the U-Net and {:.3f} to {:.3f} for SegFormer".format(
        *far["unet"]["ap_change_ci"]["crop"], *far["segformer"]["ap_change_ci"]["crop"]) in tex
    share = [round(100*d["central_share"][k]) for k in ("center", "outer")]
    assert "in {}\\% of their windows in the central view and in {}\\% in the outer".format(*share) in tex
    assert d["moved"]["clusters"] == 194 and "all 194 terrain clusters" in tex
    assert "becomes {:.3f} to {:.3f}.".format(*d["moved"]["unet"]["today"]["ap_change_ci"]["crop"]) in tex
    ranges = []
    for kind in ("unet", "segformer"):
        single = d["moved"][kind]["shift"]["single_ap"]
        for arm in ("tile", "crop"):
            scores = [v for k, v in single.items() if k.startswith(arm)]
            ranges += [min(scores), max(scores)]
        for key, m in d["moved"][kind].items():
            m0 = evidence["today"]["test"][kind][key] if key.startswith("today") else evidence["offcenter"]["windows"][kind]["test"][key]
            for arm in ("shift", "crop"):
                assert abs(m["ap"][arm]-m0["ap"][arm]) < 1e-5
                assert np.array_equal(np.sign(m["ap_change_ci"][arm]), np.sign(m0["ap_change_ci"][arm]))
    assert "{:.3f} to {:.3f} for full tiles and {:.3f} to {:.3f} for crops in the U-Net, and {:.3f} to {:.3f} and {:.3f} to {:.3f} in Seg".format(*ranges) in tex
    m = d["padding"]
    assert "shrinks to {:.2f} points ({:.2f} to {:.2f})".format(*(100*x for x in (m["gap"], *m["gap_ci"]))) in tex


def test_overlap_numbers_typed_in_the_text():
    from analysis.split_audit import JSON
    tex = " ".join((paper.REPORT / "report.tex").read_text(encoding="utf8").split())
    views = json.loads(JSON.read_bytes())["views"]
    t, p = views["test"], views["val"]["proximity_calibrated"]
    share = 100*t["repeated_positives"]/t["positives"]
    far = t["median_border_distance"]
    for text in (f"{t['repeated_positives']:,} ({share:.0f}\\%) repeat",
                 f"median of {t['median_shift']:.0f} cells over pairs and {t['median_shift_of_positives']:.0f} cells",
                 f"is {far['center']:.0f} cells in the central view and {far['outer']:.0f} in the outer",
                 f"hold {100*t['top_ten']/t['matched_positives']:.0f}\\% of them and two of which "
                 f"hold {100*t['top_two']/t['matched_positives']:.0f}\\%",
                 f"On the {p['pixels']:,} matched",
                 f"average {100*p['center']:.2f}\\% in the central view and {100*p['outer']:.2f}\\%",
                 f"while {100*p['observed']:.2f}\\% of these pixels burn"):
        assert text in tex, text


def test_interpolated_area_of_two_level_scores():
    """Persistence has one operating point, so its interpolated area has a closed form."""
    tn, fp, fn, tp = paper.PERSISTENCE
    slope = fn/(fn+tn)
    offset = tp - slope*(tp+fp)
    area = slope*(fn + offset*np.log((tn+fp+fn+tp)/(tp+fp))) + tp/(tp+fp)*tp
    p = np.repeat([0., 1., 0., 1.], paper.PERSISTENCE)
    fire = np.repeat([False, False, True, True], paper.PERSISTENCE)
    assert paper.huot.interpolated(p, fire) == pytest.approx(area/(tp+fn))
    assert round(area/(tp+fn), 4) == .1155


def test_archived_illustrations():
    for key, expected in paper.ARCHITECTURE.items():
        assert paper.digest(paper.REPORT/"figures"/(key+".pdf")) == expected


def test_rendered_panels(evidence):
    pytest.importorskip("fontTools")
    pytest.importorskip("brotli")
    pytest.importorskip("reportlab")
    from analysis.paper_figures import render
    pdf = render(evidence)
    assert pdf == (paper.REPORT/paper.PLOTS).read_bytes()
    assert pdf.count(b"/Type /Page\n") == 4 and b"/Subtype /Image" not in pdf
