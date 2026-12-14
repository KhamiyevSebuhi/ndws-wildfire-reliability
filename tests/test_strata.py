import json

import numpy as np
import pytest

from analysis.strata import make_strata
from src.constants import INPUT_CHANNELS, MISSING_TEMP_K, N_CHANNELS, PREV_FIRE_IDX, TMMX_IDX


def _tiles(values):
    x = np.zeros((len(values), N_CHANNELS, 8, 8), dtype=np.float32)
    x[:, TMMX_IDX] = MISSING_TEMP_K
    for channel in ("vs", "elevation", "NDVI"):
        x[:, INPUT_CHANNELS.index(channel)] = np.asarray(values)[:, None, None]
    return x


def _run(folder, train, val, assess, target=None):
    # No other splits or labels on disk are needed.
    np.save(folder / "train_x.npy", train)
    np.save(folder / "val_x.npy", val)
    prev = val[assess, PREV_FIRE_IDX]
    return make_strata(folder, assess, prev, np.zeros_like(prev) if target is None else target)


def test_training_only_terciles_missing_weather_and_boundary_ties(tmp_path):
    train = _tiles([1, 2, 3, 4, 5, 6, 7, 999])
    train[-1, TMMX_IDX] = 0
    val = _tiles([999, 3, 5, 6, 0])
    val[1, TMMX_IDX, :6] = 0
    val[1, INPUT_CHANNELS.index("vs"), :6] = 99
    val[-1, TMMX_IDX] = 0
    val[3, INPUT_CHANNELS.index("NDVI")] = np.nan
    masks, cuts = _run(tmp_path, train, val, [1, 2, 3, 4])
    json.dumps(cuts, allow_nan=False)
    wind = cuts["wind"]
    assert (wind["lower"], wind["upper"]) == (3, 5)
    assert wind["train_counts"] == {"low": 3, "middle": 2, "high": 2, "missing": 1}
    assert wind["assessment_counts"] == dict.fromkeys(wind["train_counts"], 1)
    for i, level in enumerate(("low", "middle", "high", "missing")):
        assert masks[f"wind/{level}"][i].all()
    assert masks["elevation/low"][3].all()
    assert masks["ndvi/missing"][2].all()
    for name in ("wind", "elevation", "ndvi"):
        group = [m for k, m in masks.items() if k.startswith(name + "/")]
        assert all(m.dtype == bool and m.shape == (4, 8, 8) for m in group)
        assert np.all(np.sum(group, axis=0) == 1)


def test_spatial_partitions_and_distance_boundaries(tmp_path):
    val = _tiles([1, 2])
    val[0, PREV_FIRE_IDX, 0, 0] = 1
    val[0, PREV_FIRE_IDX, 0, 1] = -1
    target = np.zeros((2, 8, 8))
    target[0, 1, 0] = -1
    target[0, 3, 4] = 1
    masks, cuts = _run(tmp_path, _tiles([1, 1, 1]), val, [0, 1], target)
    assert cuts["wind"]["assessment_counts"] == {"low": 1, "middle": 0, "high": 1, "missing": 0}
    eligible = (target != -1) & (val[:, PREV_FIRE_IDX] == 0)
    for prefix in ("location/", "distance/"):
        group = [m for k, m in masks.items() if k.startswith(prefix)]
        np.testing.assert_array_equal(np.sum(group, axis=0), eligible)
    assert masks["location/center"][:, 2:6, 2:6].all()
    assert masks["location/center"].sum() == 32
    assert masks["distance/adjacent"][0, 1, 1]
    assert masks["distance/to_5px"][0, 3, 4]
    assert masks["distance/over_5px"][0, 4, 4]
    assert masks["distance/no_fire_tile"][1].all()
    assert not masks["distance/no_fire_tile"][0].any()


def test_reject_missing_training_group_or_misaligned_maps(tmp_path):
    train, val = _tiles([1, 2]), _tiles([1, 2])
    train[:, TMMX_IDX] = 0
    with pytest.raises(ValueError, match="training values for wind"):
        _run(tmp_path, train, val, [0])
    zeros = np.zeros((2, 8, 8))
    with pytest.raises(ValueError, match="unique"):
        make_strata(tmp_path, [0, 0], zeros, zeros)
    with pytest.raises(ValueError, match="Previous fire"):
        make_strata(tmp_path, [0, 1], zeros + 1, zeros)
