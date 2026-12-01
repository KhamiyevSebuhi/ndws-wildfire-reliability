"""metrics.py checked against small examples computed by hand."""

import math

import numpy as np
import pytest

from src.metrics import (average_precision, best_f1_threshold, bootstrap_ci,
                         compute_metrics)

PROB = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
Y = np.array([1, 0, 1, 0, 1, 0])


def test_hand_example_threshold_metrics():
    # threshold 0.5 -> pred = [1,1,1,1,0,0]: TP=2, FP=2, FN=1, TN=1
    m = compute_metrics(PROB, Y, threshold=0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 2, 1, 1)
    assert m["precision"] == pytest.approx(2 / 4)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 * 2 / (2 * 2 + 2 + 1))  # 4/7
    assert m["iou"] == pytest.approx(2 / (2 + 2 + 1))          # 2/5


def test_hand_example_auc_pr():
    # P@k: 1, 1/2, 2/3, 2/4, 3/5, 3/6 ; recall steps of 1/3 at ranks 1, 3, 5
    # AP = 1/3*1 + 1/3*2/3 + 1/3*3/5 = 34/45
    assert compute_metrics(PROB, Y)["auc_pr"] == pytest.approx(34 / 45)


def test_ties_are_one_threshold():
    # all three 0.5 scores enter together: P=2/3 at R=1 -> AP = 2/3
    assert average_precision([0.5, 0.5, 0.5, 0.1], [1, 0, 1, 0]) == pytest.approx(2 / 3)


def test_unknown_and_invalid_pixels_are_ignored():
    base = compute_metrics(PROB, Y)
    prob = np.r_[PROB, 0.99, 0.99]
    y = np.r_[Y, -1, 0]                       # one unknown label
    valid = np.r_[np.ones(6, bool), True, False]  # one pixel masked out
    m = compute_metrics(prob, y, valid)
    for k in ["precision", "recall", "f1", "iou", "auc_pr", "tp", "fp", "fn", "tn"]:
        assert m[k] == pytest.approx(base[k]), k
    assert m["n_valid"] == 6


def test_perfect_and_empty_cases():
    m = compute_metrics([0.9, 0.1], [1, 0])
    assert m["f1"] == m["iou"] == m["auc_pr"] == 1.0
    m = compute_metrics([0.9, 0.1], [0, 0])   # no fire at all
    assert m["recall"] == m["f1"] == 0.0 and math.isnan(m["auc_pr"])


def test_accepts_torch_and_4d_shapes():
    torch = pytest.importorskip("torch")
    prob = torch.rand(2, 1, 8, 8, generator=torch.Generator().manual_seed(0))
    y = (torch.rand(2, 1, 8, 8, generator=torch.Generator().manual_seed(1)) > 0.7).float()
    valid = torch.ones_like(y, dtype=torch.bool)
    a = compute_metrics(prob, y, valid)
    b = compute_metrics(prob.numpy(), y.numpy(), valid.numpy())
    assert a == b


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        compute_metrics(np.zeros(4), np.zeros(5))


def test_best_f1_threshold():
    # F1 per candidate threshold: .9->.5 .8->.4 .7->.667 .6->.571 .2->.75 .1->.667
    t, f1 = best_f1_threshold(PROB, Y)
    assert t == pytest.approx(0.2) and f1 == pytest.approx(0.75)
    assert compute_metrics(PROB, Y, threshold=t)["f1"] == pytest.approx(0.75)


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(0)
    y = (rng.random((50, 16, 16)) > 0.9).astype(np.int8)
    prob = np.clip(y * 0.6 + rng.random(y.shape) * 0.5, 0, 1)
    est = compute_metrics(prob, y)
    ci = bootstrap_ci(prob, y, n_boot=200, with_auc_pr=True)
    for k in ["precision", "recall", "f1", "iou", "auc_pr"]:
        assert ci[k][0] <= est[k] <= ci[k][1], k
    assert ci == bootstrap_ci(prob, y, n_boot=200, with_auc_pr=True)  # deterministic


def test_matches_sklearn_when_available():
    try:
        from sklearn.metrics import average_precision_score, f1_score, jaccard_score
    except Exception:  # sklearn missing or blocked (e.g. Windows Application Control)
        pytest.skip("scikit-learn not importable here")
    rng = np.random.default_rng(1)
    y = (rng.random(5000) > 0.95).astype(int)
    prob = np.round(np.clip(0.3 * y + rng.random(5000) * 0.7, 0, 1), 2)  # rounding creates ties
    m = compute_metrics(prob, y, threshold=0.5)
    assert m["auc_pr"] == pytest.approx(average_precision_score(y, prob))
    assert m["f1"] == pytest.approx(f1_score(y, prob >= 0.5))
    assert m["iou"] == pytest.approx(jaccard_score(y, prob >= 0.5))
