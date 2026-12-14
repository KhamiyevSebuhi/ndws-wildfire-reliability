"""Exercise the validation gallery with synthetic tile masks only."""

import csv

import numpy as np
import pytest

from analysis.gallery import _decisions, _select, make_gallery


def test_gallery_ignores_unassessed_and_small_tiles_and_breaks_ties_by_id():
    y = np.ones((16, 2, 5), dtype=np.int8)
    y[1, 0, 0] = -1  # Nine observed fire pixels.
    p = np.zeros_like(y, dtype=np.float16)
    p[:2] = 1  # Perfect but outside the assessment or below minimum support.
    rows = _select(y, p, np.arange(15, 0, -1), 0.5)
    assert [r["tile_index"] for r in rows] == list(range(2, 14))
    assert [r["group"] for r in rows] == ["best"] * 6 + ["worst"] * 6
    assert all(r["eligible_tiles"] == 14 and r["assessed_tiles"] == 15 for r in rows)


def test_decisions_match_observed_counts_and_do_not_round_the_threshold():
    y = np.array([0, 1, 0, 1, -1])
    p = np.array([0, .5, 1, 0, 1], dtype=np.float16)
    np.testing.assert_array_equal(_decisions(y, p, .5), [0, 1, 2, 3, 4])
    assert _decisions(y, p, .50001)[1] == 3


def test_gallery_rejects_ambiguous_or_insufficient_samples():
    y = np.ones((12, 4, 4), dtype=np.int8)
    p = y.astype(float)
    for ids in ([0] * 12, [-1], [12], [1.5]):
        with pytest.raises(ValueError, match="indices"):
            _select(y, p, ids, .5)
    with pytest.raises(ValueError, match="disjoint"):
        _select(y, p, np.arange(11), .5)
    with pytest.raises(ValueError, match="threshold"):
        _select(y, p, np.arange(12), np.nan)


def test_gallery_writes_one_figure_and_matching_counts(tmp_path):
    y = np.zeros((12, 4, 4), dtype=np.int8)
    y[:, :3] = 1
    y[:, 3, 0] = -1
    p = np.zeros_like(y, dtype=np.float16)
    for i in range(len(y)):
        p[i].flat[:i] = .5
    p[:, 3, :2] = 1  # One unknown and one false alert for each tile.
    out = tmp_path / "gallery"
    make_gallery(out, np.zeros_like(y), y, p[:, None], np.arange(12), .5)
    with (out / "gallery.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["tile_index"]) for r in rows] == [11, 10, 9, 8, 7, 6, 0, 1, 2, 3, 4, 5]
    assert [int(r["rank"]) for r in rows] == list(range(1, 7)) * 2
    for row in rows:
        hits = int(row["tile_index"])
        assert int(row["tp"]) == hits and int(row["fn"]) == 12 - hits
        assert int(row["fp"]) == 1 and int(row["tn"]) == 2
        assert int(row["unknown_pixels"]) == 1 and int(row["observed_pixels"]) == 15
        assert float(row["f1"]) == pytest.approx(2 * hits / (hits + 13))
    assert (out / "gallery.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
