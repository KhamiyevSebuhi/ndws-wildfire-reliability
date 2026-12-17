"""Checks for updated model exports and paired validation comparisons."""

import unittest
from unittest.mock import patch

import numpy as np

from analysis.fp32 import ap, full_metrics, load_package
from src.metrics import average_precision
from analysis.refresh import SEEDS, checked, paired, verify


class TestRefresh(unittest.TestCase):
    def setUp(self):
        self.p = np.array([.95, .01, .10, .02], dtype=np.float32).reshape(2, 1, 2)
        self.y = np.array([1, 0, 0, -1]).reshape(self.p.shape)
        self.prev = np.zeros_like(self.y)
        self.ref = dict(ap=1, new_ap=1, tp=1, fp=0)

    def test_average_precision_with_ties(self):
        rng = np.random.default_rng(32)
        for n in (5, 100, 4000):
            scores = rng.integers(8, size=n) / 8
            labels = rng.random(n) < .08
            labels[0] = True
            self.assertAlmostEqual(ap(scores, labels), average_precision(scores, labels))

    def test_full_budget_excludes_unknowns_and_shares_ties(self):
        y = np.zeros(201, dtype=int)
        y[:3] = [-1, 1, 0]
        y[-1] = 1
        p = np.full(201, .3, dtype=np.float32)
        p[0] = .99
        prev = np.zeros_like(y)
        prev[-1] = -1
        stats = full_metrics(p, y, prev)
        self.assertAlmostEqual(stats["recall_0.01"], .01)
        self.assertAlmostEqual(stats["new_ap"], 1 / 199)
        self.assertAlmostEqual(stats["ap"], .01)

    def test_full_budget_partial_tie_is_order_invariant(self):
        # 299 valid pixels allow two alerts. One goes to the highest score,
        # and the other is shared by three pixels including one fire.
        p = np.zeros(300, dtype=np.float32)
        y = np.zeros(300, dtype=int)
        p[:5] = [1., .9, .8, .8, .8]
        y[:5] = [-1, 1, 1, 0, 0]
        for step in (1, -1):
            stats = full_metrics(p[::step], y[::step], np.zeros_like(y))
            self.assertAlmostEqual(stats["recall_0.01"], (1 + 1/3) / 2)

    def test_full_budget_below_one_alert(self):
        stats = full_metrics(self.p, self.y, self.prev)
        self.assertEqual(stats["recall_0.01"], 0.)

    @patch("analysis.fp32.digest", return_value="changed")
    def test_reject_foreign_archive_before_parsing(self, _):
        with self.assertRaisesRegex(ValueError, "original complete"):
            load_package(None, None, None)

    def test_single_channel_and_unknown_target(self):
        p, m = verify(self.p[:, None], self.y, self.prev, self.ref)
        np.testing.assert_array_equal(p, self.p)
        self.assertEqual(m["n_valid"], 3)

    def test_wrong_order_or_reference(self):
        with self.assertRaisesRegex(ValueError, "Full validation"):
            verify(self.p[::-1], self.y, self.prev, self.ref)
        with self.assertRaisesRegex(ValueError, "New-fire"):
            verify(self.p, self.y, self.prev, dict(self.ref, new_ap=.25))

    def test_invalid_probability(self):
        for value in [np.nan, 2., -1.]:
            with self.assertRaises(ValueError):
                verify(np.full_like(self.p, value), self.y, self.prev, self.ref)
        with self.assertRaisesRegex(ValueError, "FP32"):
            verify(self.p.astype("f2"), self.y, self.prev, self.ref)

    def test_changed_population(self):
        with self.assertRaisesRegex(ValueError, "population"):
            checked(dict(tp=10, fp=10, fn=20, tn=30))

    @patch("analysis.refresh.checked", side_effect=lambda row: row)
    def test_paired_direction_and_matching(self, _):
        rows = [dict(arm=arm, seed=s, steps=6552, policy="terminal",
                     ap=.4 + .01 * i, new_ap=.3, f1=.25, brier=.02 - .001 * i,
                     **{"recall_0.01": .2})
                for i, arm in enumerate(("T0", "T1", "T2")) for s in SEEDS]
        rows[-1]["brier"] = .03
        result = paired(rows[::-1])
        self.assertEqual(result["ap"]["improved"], 6)
        self.assertEqual(result["brier"]["improved"], 5)
        self.assertEqual(result["new_ap"]["improved"], 0)
        for changed in (rows[:-1], rows + rows[:1], [dict(rows[0], steps=50)] + rows[1:]):
            with self.assertRaises(ValueError):
                paired(changed)


class TestComparison(unittest.TestCase):
    def test_reference_checks_ties_and_threshold(self):
        from analysis.comparison import check_reference
        scores = np.array([.8, .2, .4, .6])
        y = np.array([1, 0, 0, 1])
        expected = dict(tp=2, fp=0, fn=0, tn=2, n_valid=4, pos_rate=.5, threshold=.6,
                        auc_pr=1., precision=1., recall=1., f1=1., iou=1.,
                        top1_alerts=1, top1_hits=1, top1_precision=1., top1_recall=.5)
        self.assertEqual(check_reference(scores, y, .6, expected), expected)
        with self.assertRaises(ValueError):
            check_reference(scores, y, .61, expected)

    def test_paired_error_masks_unknown_and_resamples_components(self):
        from analysis.comparison import paired_brier
        y = np.array([1, 0, 0, -1]).reshape(4, 1, 1)
        a = np.array([0., 1., 0., 1.]).reshape(y.shape)
        b = np.array([1., 0., 1., 0.]).reshape(y.shape)
        result = paired_brier(a, b, y, [3, 3, 7, 7])
        self.assertAlmostEqual(result["delta"], -1/3)
        self.assertEqual(result["components"], 2)
        self.assertEqual(result["ci95"], [-1, 1])
        with self.assertRaises(ValueError):
            paired_brier(a, b, y, [1])
        with self.assertRaises(ValueError):
            paired_brier(a, b, -np.ones_like(y), [1, 1, 1, 1])

    def test_published_records(self):
        import json
        from analysis.comparison import OUT, audit
        r = json.loads((OUT / "comparison.json").read_text(encoding="utf-8"))
        audit(r)
        r["models"]["NDWS_v1"]["strata"]["all"]["tp"] += 1
        with self.assertRaises(ValueError):
            audit(r)
