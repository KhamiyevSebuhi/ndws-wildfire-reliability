"""Small checks for Phase 5D ranking metrics."""
import numpy as np
import pytest

from tools.phase5d.analyze import alert_budgets


def test_alert_budget_distributes_boundary_ties_without_label_order():
    labels = np.zeros((2, 10, 10), dtype=np.int8)
    labels[0, 0, 0] = 1
    labels[1, 0, 0] = 1
    scores = np.zeros_like(labels, dtype=np.float32)
    scores[0, 0, 0] = .8
    scores[1, 0, 1] = .8
    result = alert_budgets(scores, labels)["0.005"]
    assert result["alerts"] == 1
    assert result["boundary_ties"] == 2
    assert result["tie_fraction"] == .5
    assert result["tp"] == .5 and result["fp"] == .5 and result["fn"] == 1.5
    assert result["precision"] == .5 and result["recall"] == .25
    assert result["false_alert_pixels_per_tile"]["mean"] == .25
    shuffled = alert_budgets(scores[::-1], labels[::-1])["0.005"]
    assert shuffled == result


def test_alert_budget_ignores_unknown_high_score():
    labels = np.zeros((3, 10, 10), dtype=np.int8)
    scores = np.zeros_like(labels, dtype=np.float32)
    labels[0, 0, 0] = -1
    scores[0, 0, 0] = 1
    labels[0, 0, 1] = 1
    scores[0, 0, 1] = .7
    result = alert_budgets(scores, labels)["0.005"]
    assert result["alerts"] == result["tp"] == 1
    assert result["fp"] == result["fn"] == 0
    assert result["boundary_score"] == pytest.approx(.7)
