"""Checks for calibration bounds derived from class histograms."""

import unittest
from pathlib import Path

import numpy as np

from analysis.archived import collect, histogram_bounds, operating_points, persistence_bounds


class ArchivedTests(unittest.TestCase):
    def test_hand_calculation_with_floor(self):
        # One positive and one negative in [0, .25), two negatives in [.25, 1].
        row = histogram_bounds([1e-8, .25, 1], [1, 2], [1, 0])
        self.assertEqual(row["prevalence"], 1 / 4)
        self.assertEqual((row["mean_lo"], row["mean_hi"]), (1 / 8, 5 / 8))
        self.assertEqual((row["bias_lo"], row["bias_hi"]), (-1 / 8, 3 / 8))
        self.assertEqual((row["ece_lo"], row["ece_hi"]), (1 / 4, 3 / 4))
        self.assertEqual((row["brier_lo"], row["brier_hi"]), (11 / 64, 49 / 64))

    def test_empty_bin_and_observed_frequency_inside_interval(self):
        row = histogram_bounds([1e-8, .2, .8, 1], [0, 1, 0], [0, 1, 0])
        self.assertEqual(row["ece_lo"], 0)
        self.assertAlmostEqual(row["ece_hi"], .3)

    def test_counts_match_raw_scores_at_edges_including_ties(self):
        edges = np.array([1e-8, .25, .5, 1.0])
        scores = np.array([0, 1e-9, .1, .25, .25, .5, .7, 1])
        fire = np.array([False, True, False, True, False, False, True, True])
        hist = [np.histogram(np.maximum(scores[mask], edges[0]), bins=edges)[0]
                for mask in (~fire, fire)]
        points = list(operating_points(edges, *hist))
        self.assertEqual([p["threshold"] for p in points], [0, .25, .5])
        for p in points:
            pred = scores >= p["threshold"]
            self.assertEqual(p["tp"], (pred & fire).sum())
            self.assertEqual(p["fp"], (pred & ~fire).sum())
            self.assertEqual(p["tn"], (~pred & ~fire).sum())
            self.assertEqual(p["fn"], (~pred & fire).sum())
        row = histogram_bounds(edges, *hist)
        ids = np.searchsorted(edges[1:-1], scores, side="right")
        ece = np.abs(np.bincount(ids, weights=scores - fire)).sum() / len(scores)
        for name, actual in (("ece", ece), ("brier", np.mean((scores - fire)**2)),
                             ("mean", scores.mean()), ("bias", scores.mean() - fire.mean())):
            self.assertLessEqual(row[name + "_lo"], actual)
            self.assertGreaterEqual(row[name + "_hi"], actual)

    def test_invalid_histograms(self):
        for edges, neg, pos in [
            ([0, 0, 1], [1, 2], [0, 0]), ([0, np.nan, 1], [1, 2], [0, 0]),
            ([0, .9], [1], [0]), ([0, 1], [1, 2], [0]), ([0, 1], [-1], [2]),
            ([0, 1], [1], [.5]), ([0, 1], [0], [0]),
        ]:
            with self.subTest(edges=edges, neg=neg, pos=pos), self.assertRaises(ValueError):
                histogram_bounds(edges, neg, pos)

    def test_binary_persistence(self):
        row = persistence_bounds(dict(n_valid=10, tp=3, fp=1, fn=2, tn=4))
        self.assertEqual(row["mean_hi"], .4)
        self.assertAlmostEqual(row["bias_lo"], -.1)
        for key in ("ece_lo", "ece_hi", "brier_lo", "brier_hi"):
            self.assertEqual(row[key], .3)

    def test_real_validation_inventory(self):
        rows, points = collect(Path(__file__).resolve().parents[1])
        self.assertEqual(len({r["run_id"] for r in rows}), 12)
        self.assertEqual(len(points), 11 * 65 + 1)
        for row in rows:
            self.assertEqual((row["n_valid"], row["n_fire"]), (7_500_385, 102_594))
            self.assertLessEqual(row["ece_lo"], row["ece_hi"])
        self.assertEqual(sum(p["threshold"] == .5 for p in points), len(rows))
