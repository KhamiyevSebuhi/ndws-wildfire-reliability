"""Regression checks for the official-test edition of the IEEE paper."""

import copy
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
    assert len(set(labels)) == len(labels) == tex.count(r"\begin{table}") == 12
    assert all(tex.count(key) == 1 for key in labels)
    assert sum(" & " in row for row in generated.splitlines()) == 63
    assert "0.38207 & 0.29375 & 36.25" in generated
    assert "Four models & 2 & Floor & 587 & 44,086" in generated
    assert r"\rowsBudget" in tex
    assert tex.count(r"\begin{figure*}") == 5
    assert "/tree/v1.0-final" in tex
    assert all(r"\ref{"+label+"}" in tex for label in re.findall(r"\\label\{((?:tab|fig):[^}]+)\}", tex))


@pytest.mark.parametrize("group", ["baseline", "ranking", "calibration", "paired", "reserve"])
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
    else:
        d["spatial"]["budgets"][paper.PROX][-1]["tp"] += 1
    assert paper.tables(d) != paper.tables(evidence)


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
    assert pdf.count(b"/Type /Page\n") == 3 and b"/Subtype /Image" not in pdf
