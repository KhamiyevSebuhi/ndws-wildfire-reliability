"""Regression checks for both FP32 metric schemas."""

import unittest

import numpy as np

from analysis.fp32 import EXPORT_METRICS, RUN_METRICS, compare


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.full = dict.fromkeys(EXPORT_METRICS, .25)
        self.source = dict.fromkeys(EXPORT_METRICS, "0.25")

    def test_published_schemas(self):
        short = {k: self.source[k] for k in RUN_METRICS}
        compare(self.full, [short], fields=RUN_METRICS)
        compare(self.full, [self.source, self.full])
        with self.assertRaisesRegex(ValueError, "precision"):
            compare(self.full, [short])

    def test_require_each_metric_on_both_sides(self):
        for key in EXPORT_METRICS:
            with self.subTest(metric=key):
                incomplete = self.full.copy()
                del incomplete[key]
                with self.assertRaisesRegex(ValueError, key):
                    compare(incomplete, [self.source])
                with self.assertRaisesRegex(ValueError, key):
                    compare(self.full, [self.source, incomplete])

    def test_invalid_even_when_both_sides_match(self):
        for bad in (None, "", "  ", "abc", True, "NaN", np.nan, np.inf, "-inf", -.1, 1.5):
            with self.subTest(value=bad):
                broken = dict(self.full, ap=bad)
                for left, right in ((broken, self.full), (self.full, broken), (broken, broken)):
                    with self.assertRaisesRegex(ValueError, "ap"):
                        compare(left, [right])

    def test_missing_reference(self):
        for rows in ([], [None], [{}]):
            with self.assertRaises(ValueError):
                compare(self.full, rows)

    def test_tolerance_does_not_apply_to_manifest_and_csv(self):
        near = dict(self.source, f1=.25 + 1e-9)
        compare(self.full, [near])
        with self.assertRaisesRegex(ValueError, "f1"):
            compare(self.full, [near], atol=0.)
        with self.assertRaisesRegex(ValueError, "f1"):
            compare(self.full, [dict(self.source, f1=.26)])


if __name__ == "__main__":
    unittest.main()
