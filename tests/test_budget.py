"""Synthetic checks for pooled validation alert budgets."""

import numpy as np
import pytest

from analysis.budget import boundary, budget_rows


def example(flip=False):
    scores = np.array([1., .9, .8, .8, .8, .4, .3, .2]).reshape(2, 1, 4)
    y = np.array([-1, 1, 1, 0, 0, 1, 1, 0]).reshape(scores.shape)
    if flip:
        y[y != -1] = 1 - y[y != -1]
    prev = np.array([0, 1, 0, 0, 0, 0, -1, 0]).reshape(scores.shape)
    center = np.zeros_like(y, dtype=bool)
    center[:, :, :2] = True
    far = np.array([1, 0, 1, 0, 1, 0, 0, 1], dtype=bool).reshape(scores.shape)
    masks = {"location/center": center, "location/outside": ~center, "distance/over_5px": far}
    return {r["group"]: r for r in budget_rows(scores, y, prev, masks, .4)}


def test_pooling_excludes_unknown_targets_and_shares_ties_across_tiles():
    rows = example()
    r = rows["overall"]
    assert r["pixels"] == 7 and r["pooled_ties"] == 3
    assert r["cutoff"] == .8 and r["tie_weight"] == pytest.approx(.6)
    assert r["alerts"] == pytest.approx(2.8)
    assert (r["tp"], r["fp"], r["fn"]) == pytest.approx((1.6, 1.2, 2.4))
    assert r["f1"] == pytest.approx(3.2 / 6.8)
    assert rows["new_fire"]["pixels"] == 5
    assert rows["new_fire"]["alerts"] == pytest.approx(1.8)
    assert rows["location/center"]["alerts"] == pytest.approx(.6)
    assert rows["location/outside"]["alerts"] == pytest.approx(1.2)


def test_labels_do_not_change_rank_or_budget_and_groups_add_up():
    rows, flipped = example(), example(flip=True)
    for group, row in rows.items():
        for key in ("cutoff", "tie_weight", "pooled_ties", "alerts"):
            assert row[key] == pytest.approx(flipped[group][key])
        assert row["tp"] == pytest.approx(flipped[group]["fp"])
    for parent, suffix in (("new_fire", ""), ("distance/over_5px", "/over_5px")):
        for key in ("alerts", "pixels", "fires", "tp", "fp", "fn"):
            total = sum(rows[f"location/{zone}{suffix}"][key] for zone in ("center", "outside"))
            assert total == pytest.approx(rows[parent][key])


def test_all_tied_and_exact_integer_boundary():
    assert boundary(np.ones(20), .01) == (1., 20, .01)
    assert boundary(np.array([.3, .5, .5, .2]), .5) == (.5, 2, 1.)
    with pytest.raises(ValueError, match="nonempty"):
        boundary(np.array([]), .01)
    with pytest.raises(ValueError, match="fraction"):
        boundary(np.ones(3), 0)


def test_reserve_keeps_total_and_never_demotes_a_group_already_above_floor():
    scores = np.array([.9, .8, .7, .5, .2, .2]).reshape(1, 1, 6)
    y = np.array([0, 1, -1, 1, 1, 0]).reshape(scores.shape)
    priority = scores == .2
    masks = {"distance/over_5px": priority, "location/outside": priority,
             "location/center": ~priority}

    def run(q, minimum):
        return {r["group"]: r for r in budget_rows(q, y, np.zeros_like(y), masks,
                                                   .4, reserve=minimum)}

    result = run(scores, .5)
    assert result["overall"]["alerts"] == 2
    assert result["location/outside"]["tp"] == .5
    assert result["location/outside"]["fp"] == .5
    assert result["overall"]["cutoff"] is None
    assert run(1 - scores, .5) == run(1 - scores, 0)
