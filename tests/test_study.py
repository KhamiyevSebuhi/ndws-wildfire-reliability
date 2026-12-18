"""Small synthetic maps for translation, calibration and uncertainty checks."""

import numpy as np
import pytest
from scipy.special import expit

from analysis.overlap import grouped_folds, separate, translated_pairs
from analysis.study import fit_scaling, logits, operating_point, summarize
from src.constants import N_CHANNELS
from src.metrics import compute_metrics


def test_shift_cutoff_and_indirect_links():
    raster = np.random.default_rng(8).normal(size=(N_CHANNELS, 8, 25)).astype(np.float32)
    x = np.stack([raster[:, :, i:i + 8] for i in [0, 4, 8, 13]])
    assert list(translated_pairs(x)) == [(0, 1, 0, -4, 32), (1, 2, 0, -4, 32)]
    assert len(list(translated_pairs(x[:1], x[1:]))) == 1
    fit, groups, info = separate(x, [1, 2, 3], [0])
    assert list(fit) == [3] and groups[0] == groups[2] != groups[3]
    assert info["fit_direct_matches"] == 1 and info["fit_retained"] == 1
    with pytest.raises(ValueError, match="partition"):
        separate(x, [1, 2, 3], [1])
    with pytest.raises(ValueError, match="No unlinked"):
        separate(x[:3], [1, 2], [0])


def test_fold_exclusion_is_transitive_and_complete():
    initial, assess = np.arange(4), np.arange(4, 8)
    groups = np.array([2, 3, 3, 4, 2, 2, 3, 5])
    folds = list(grouped_folds(initial, assess, groups, 2026, folds=3))
    assert np.all(np.sum([held for _, held in folds], axis=0) == 1)
    for fit, held in folds:
        assert set(fit) <= set(initial)
        assert not set(groups[fit]) & set(groups[assess[held]])
        assert held[0] == held[1]


def test_all_channels_and_signed_zero():
    x = np.zeros((2, N_CHANNELS, 4, 4), dtype=np.float32)
    x[0] = -0.
    assert len(list(translated_pairs(x))) == 1
    x[0, -1] = 1.
    assert not list(translated_pairs(x))


def test_scaling_recovers_rates_ignoring_unknowns_and_ties():
    p = np.array([.2] * 10 + [.7] * 10 + [1.], dtype=np.float16)
    y = np.array([1] + [0]*9 + [1]*4 + [0]*6 + [-1])
    slope, intercept = fit_scaling(p, y)
    assert slope > 0 and np.isfinite(logits(np.array([0., 1.]))).all()
    np.testing.assert_allclose(expit(slope * logits(p[[0, 10]]) + intercept),
                               [.1, .4], atol=1e-6)
    with pytest.raises(ValueError, match="both labels"):
        fit_scaling(p, np.zeros_like(y))


def test_component_intervals_and_counts_use_same_mask():
    p = np.array([.5, .1, .8, .9, .7, .2]).reshape(3, 1, 2)
    y = np.array([1, 1, 0, -1, 1, 0]).reshape(p.shape)
    mask = y != -1
    r = summarize(p >= .5, y, mask, np.array([1, 1, 1]))
    reference = compute_metrics(p, y)
    for k in ("tp", "fp", "fn", "tn", "recall", "f1"):
        assert r[k] == reference[k]
    assert r["recall_lo"] == r["recall_hi"] == r["recall"]
    assert r["f1_lo"] == r["f1_hi"] == r["f1"]
    assert operating_point(p[mask], y[mask], .5) == (r["f1"], r["recall"], r["fp"])
