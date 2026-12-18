"""Regression checks for both FP32 schemas and the offline validation replay."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analysis.fp32 import EXPORT_METRICS, RUN_METRICS, compare
from analysis.refresh import OUT
from analysis.reproduce import BUNDLE, check_record, load_bundle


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


class TestOfflineReplay(unittest.TestCase):
    def test_original_predictions_and_geometry(self):
        record = json.loads((OUT / "comparison.json").read_text(encoding="utf-8"))
        inputs = load_bundle(BUNDLE, record["prediction_sha256"])
        self.assertEqual(inputs["edges"].shape, (1917, 5))
        for name in ("trio_A1", "NDWS_v1", "previous", "target"):
            self.assertEqual(inputs[name].shape, (1877, 64, 64))

    def test_reject_changed_archive_before_deserializing(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "wrong.npz"
            path.write_bytes(b"not the validation inputs")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_bundle(path, {})

    def test_exact_counts_and_finite_floats(self):
        expected = dict(count=5, metrics=[.3, None], model="x")
        self.assertEqual(check_record(dict(expected, metrics=[.3 + 1e-10, None]), expected), 2)
        for change in ({"count": 4}, {"count": 5.0}, {"metrics": [np.nan, None]},
                       {"metrics": [.31, None]}, {"metrics": []}, {"extra": 2}, {"model": "y"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_record(dict(expected, **change), expected)

    def test_key_path_on_failure(self):
        with self.assertRaisesRegex(ValueError, r"comparison\.table\[0\]\.ap"):
            check_record({"table": [{"ap": 0.}]}, {"table": [{"ap": 1.}]})


if __name__ == "__main__":
    unittest.main()
