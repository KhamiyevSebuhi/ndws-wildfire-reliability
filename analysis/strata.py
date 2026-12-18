"""Training-defined environmental groups and spatial slices of new-fire risk."""

from pathlib import Path

import numpy as np

from src.constants import (INPUT_CHANNELS, MISSING_TEMP_K, N_CHANNELS,
                           PREV_FIRE_IDX, TMMX_IDX, UNKNOWN)
from src.data import fire_distances

FEATURES = {"wind": ("vs", "m/s"), "elevation": ("elevation", "m"),
            "ndvi": ("NDVI", "raw NDWS index")}
LEVELS = ("low", "middle", "high", "missing")


def _medians(x, indices):
    """One equally weighted observation per tile. Keep the training array on disk."""
    result = {name: np.full(len(indices), np.nan) for name in FEATURES}
    for start in range(0, len(indices), 128):
        batch = slice(start, start + 128)
        rows = indices[batch]
        temp = x[rows, TMMX_IDX]
        for name, (channel, _) in FEATURES.items():
            values = x[rows, INPUT_CHANNELS.index(channel)].astype(np.float64)
            observed = np.isfinite(values)
            if name == "wind":
                observed &= np.isfinite(temp) & (temp >= MISSING_TEMP_K)
            present = observed.any(axis=(1, 2))
            values[~observed] = np.nan
            result[name][batch][present] = np.nanmedian(values[present], axis=(1, 2))
    return result


def _groups(values, edges):
    # A value equal to a boundary belongs to the lower group, including tied cuts.
    labels = np.searchsorted(edges, values, side="left")
    labels[~np.isfinite(values)] = 3
    return {level: labels == i for i, level in enumerate(LEVELS)}


def _spatial_masks(prev, target):
    """Match src.evaluate_spread, including diagonal neighbors and empty tiles."""
    eligible = (prev == 0) & (target != UNKNOWN)
    h, w = target.shape[1:]
    center = np.zeros((h, w), dtype=bool)
    center[h // 4:h - h // 4, w // 4:w - w // 4] = True
    d = fire_distances(prev)
    diagonal = np.float32(np.sqrt(2))
    return {
        "location/center": eligible & center,
        "location/outside": eligible & ~center,
        "distance/adjacent": eligible & (d <= diagonal),
        "distance/to_5px": eligible & (d > diagonal) & (d <= 5),
        "distance/over_5px": eligible & (d > 5) & np.isfinite(d),
        "distance/no_fire_tile": eligible & np.isinf(d),
    }


def make_strata(data, assess, prev, target):
    """Return pixel masks and training terciles with tile counts.

    Environmental masks cover entire assessment tiles. Intersect them with the
    desired population. Spatial masks already restrict to new-fire candidates.
    """
    data = Path(data)
    assess = np.asarray(assess)
    val = np.load(data / "val_x.npy", mmap_mode="r")
    train = np.load(data / "train_x.npy", mmap_mode="r")
    if target.ndim != 3 or prev.shape != target.shape:
        raise ValueError("Expected matching (N,H,W) fire masks")
    expected = (N_CHANNELS, *target.shape[1:])
    if val.shape[1:] != expected or train.shape[1:] != expected:
        raise ValueError("Input channels or tile dimensions do not match NDWS masks")
    if (assess.shape != (len(target),) or assess.dtype.kind not in "iu" or not assess.size
            or assess.min() < 0 or assess.max() >= len(val) or len(np.unique(assess)) != len(assess)):
        raise ValueError("Expected unique, in-range assessment indices aligned with masks")
    if not np.array_equal(val[assess, PREV_FIRE_IDX], prev):
        raise ValueError("Previous fire masks do not match assessment indices")
    if not np.isin(prev, (UNKNOWN, 0, 1)).all() or not np.isin(target, (UNKNOWN, 0, 1)).all():
        raise ValueError("Expected raw fire masks with values -1, 0, 1")

    reference = _medians(train, np.arange(len(train)))
    sample = _medians(val, assess)
    return strata_from_medians(reference, sample, prev, target)


def strata_from_medians(reference, sample, prev, target):
    """Recompute terciles from the same training medians for either input format."""
    masks, cuts = {}, {}
    for name, (channel, unit) in FEATURES.items():
        values = reference[name]
        if not np.isfinite(values).any():
            raise ValueError(f"No observed training values for {name}")
        edges = np.nanquantile(values, [1 / 3, 2 / 3])
        training = _groups(values, edges)
        groups = _groups(sample[name], edges)
        cuts[name] = {
            "channel": channel, "unit": unit,
            "lower": float(edges[0]), "upper": float(edges[1]),
            "train_counts": {k: int(v.sum()) for k, v in training.items()},
            "assessment_counts": {k: int(v.sum()) for k, v in groups.items()},
        }
        for level, tiles in groups.items():
            masks[f"{name}/{level}"] = np.broadcast_to(tiles[:, None, None], target.shape)
    masks.update(_spatial_masks(prev, target))
    return masks, cuts
