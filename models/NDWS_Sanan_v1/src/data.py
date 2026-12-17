"""Dataloader for the processed NDWS data (team interface, frozen on day 2).

    from src.data import get_dataloaders
    loaders = get_dataloaders(batch_size=64)
    for x, y, valid in loaders["train"]:
        # x     float32 (B, 12, 64, 64)  normalized with TRAIN statistics
        # y     float32 (B, 1, 64, 64)   1 fire, 0 no fire (unknown pixels set to 0)
        # valid bool    (B, 1, 64, 64)   False where the label is unknown (-1)
        loss = (per_pixel_loss * valid).sum() / valid.sum()

The test loader is only built with include_test=True (test is used once, day 7).
"""

import json
from pathlib import Path

import numpy as np

from .constants import (INPUT_CHANNELS, MISSING_TEMP_K, N_CHANNELS, PREV_FIRE_IDX, SIZE,
                        SPLITS, TMMX_IDX, WEATHER_IDX)

DEFAULT_DIR = "data/processed"


def load_stats(data_dir=DEFAULT_DIR):
    d = json.loads((Path(data_dir) / "stats.json").read_text())
    if d["channels"] != INPUT_CHANNELS:
        raise ValueError(f"Channel order in stats.json {d['channels']} != constants.INPUT_CHANNELS")
    s = d["stats"]
    arr = lambda k: np.array([s[c][k] for c in INPUT_CHANNELS], dtype=np.float32).reshape(-1, 1, 1)
    return {"lo": arr("lo"), "hi": arr("hi"), "mean": arr("mean"), "std": arr("std")}


def normalize(x, stats):
    """Raw x (..., 12, H, W) -> normalized float32. Same function for every model and baseline."""
    x = np.asarray(x, dtype=np.float32)
    out = (np.clip(x, stats["lo"], stats["hi"]) - stats["mean"]) / stats["std"]
    out[..., PREV_FIRE_IDX, :, :] = (x[..., PREV_FIRE_IDX, :, :] == 1).astype(np.float32)  # binary, -1 -> 0
    missing = weather_missing(x)
    if missing.any():
        for c in WEATHER_IDX:  # missing weather -> train mean (= 0 after normalization)
            out[..., c, :, :][missing] = 0.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def weather_missing(x):
    """Bool (..., H, W): pixels where the weather channels hold no data (max temp ~ 0 K)."""
    return np.asarray(x)[..., TMMX_IDX, :, :] < MISSING_TEMP_K


def load_split(split, data_dir=DEFAULT_DIR):
    """Raw memory-mapped arrays (x_raw, y) for analysis code. y keeps -1 for unknown."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    d = Path(data_dir)
    return np.load(d / f"{split}_x.npy", mmap_mode="r"), np.load(d / f"{split}_y.npy", mmap_mode="r")


def targets(y):
    """y with -1 -> (target 0/1 float32, valid bool)."""
    y = np.asarray(y)
    return (y == 1).astype(np.float32), y != -1


def _fire_distance_components(fire):
    rows = np.arange(fire.shape[0], dtype=np.float32)
    cols = np.arange(fire.shape[1], dtype=np.float32)
    row_offsets = (rows[:, None] - rows[None, :]) ** 2
    col_offsets = (cols[:, None] - cols[None, :]) ** 2
    horizontal = np.where(fire[:, None, :], col_offsets, np.inf)
    squared = row_offsets[:, :, None] + horizontal.min(axis=-1)[None, :, :]
    return horizontal, squared


def fire_distance(tile):
    """Exact Euclidean distance to observed fire within one tile."""
    fire = tile == 1
    if not fire.any():
        return np.full(tile.shape, np.inf, dtype=np.float32)
    _, squared = _fire_distance_components(fire)
    return np.sqrt(squared.min(axis=1))


def fire_distances(previous):
    return np.stack([fire_distance(tile) for tile in previous])


FIRE_FEATURE_MODES = {
    "distance": 1, "distance_wind": 2, "distance_slope": 2,
    "distance_density": 3, "distance_sectors": 11, "distance_wind_slope": 3,
}


def window_count(mask, radius, quadrants=False):
    """Count a square or its NW, NE, SW and SE quadrants within the tile.

    Quadrants share their center axes so they reflect symmetrically.
    """
    padded = np.pad(mask, radius)
    integral = np.pad(padded.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32),
                      ((1, 0), (1, 0)))
    height, width = mask.shape

    def count(row, col, span):
        return (integral[row + span:row + span + height, col + span:col + span + width]
                - integral[row:row + height, col + span:col + span + width]
                - integral[row + span:row + span + height, col:col + width]
                + integral[row:row + height, col:col + width])

    if quadrants:
        return np.stack([count(row, col, radius + 1) for row in (0, radius) for col in (0, radius)])
    return count(0, 0, 2 * radius + 1)


def fire_features(raw, mode, distance=None):
    """Derive model inputs from today's fire mask, weather and terrain."""
    previous = raw[PREV_FIRE_IDX]
    if mode in ("distance", "distance_density", "distance_sectors"):
        if distance is None:
            distance = fire_distance(previous)
        proximity = 1 / (1 + distance)
        if mode == "distance":
            return proximity[None]
        fire = previous == 1
        known = (previous == 0) | fire
        densities = []
        for quadrant in (False, True) if mode == "distance_sectors" else (False,):
            for radius in (2, 8):
                numerator = window_count(fire, radius, quadrants=quadrant).astype(np.float32)
                denominator = window_count(known, radius, quadrants=quadrant).astype(np.float32)
                density = numerator / np.maximum(denominator, 1)
                densities.extend(density.reshape(-1, *fire.shape))
        return np.stack((proximity, *densities))

    fire = previous == 1
    if not fire.any():
        return np.zeros((FIRE_FEATURE_MODES[mode], *previous.shape), dtype=np.float32)
    horizontal, squared = _fire_distance_components(fire)
    row, col = np.indices(fire.shape)
    source_row = squared.argmin(axis=1)
    source_col = horizontal.argmin(axis=2)[source_row, col]
    distance = np.sqrt(squared[row, source_row, col])
    proximity = 1 / (1 + distance)
    if mode in ("distance_slope", "distance_wind_slope"):
        elevation = raw[INPUT_CHANNELS.index("elevation")]
        source_elevation = elevation[source_row, source_col]
        known = np.isfinite(elevation) & np.isfinite(source_elevation) & (distance > 0)
        rise = np.subtract(elevation, source_elevation, out=np.zeros_like(distance), where=known)
        # Elevations are in meters and one NDWS pixel is nominally 1 km.
        slope = np.divide(rise, 1000 * distance, out=np.zeros_like(distance), where=known)
        if mode == "distance_slope":
            return np.stack((proximity, slope))
    bearing = raw[INPUT_CHANNELS.index("th")]
    speed = raw[INPUT_CHANNELS.index("vs")]
    known_wind = (~weather_missing(raw) & (bearing >= 0) & (bearing <= 360)
                  & np.isfinite(speed) & (speed > 0))
    radians = np.deg2rad(np.where(known_wind, bearing, 0))
    # Raster rows point south. Meteorological bearings describe where wind comes from.
    downwind = ((row - source_row) * np.cos(radians)
                - (col - source_col) * np.sin(radians))
    alignment = np.divide(downwind, distance, out=np.zeros_like(distance),
                          where=known_wind & (distance > 0))
    if mode == "distance_wind_slope":
        return np.stack((proximity, alignment, slope))
    return np.stack((proximity, alignment))


def reflect_east_west(raw, label):
    """Mirror a tile and reflect its clockwise-from-north wind bearing."""
    raw = raw[:, :, ::-1].copy()
    bearing = raw[INPUT_CHANNELS.index("th")]
    known = (~weather_missing(raw)) & (bearing >= 0) & (bearing <= 360)
    bearing[known] = (360 - bearing[known]) % 360
    return raw, label[:, ::-1]


def translate_tile(raw, label, row_shift, col_shift):
    """Translate without wrapping. Replicate environmental edges and mask new pixels."""
    height, width = label.shape
    rows = np.arange(height) - row_shift
    cols = np.arange(width) - col_shift
    inside = ((rows >= 0) & (rows < height))[:, None] & ((cols >= 0) & (cols < width))[None, :]
    rows = rows.clip(0, height - 1)
    cols = cols.clip(0, width - 1)
    shifted_raw = raw[:, rows[:, None], cols]
    shifted_label = label[rows[:, None], cols]
    shifted_raw[PREV_FIRE_IDX, ~inside] = -1
    shifted_label[~inside] = -1
    return shifted_raw, shifted_label


try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # numpy-only use (EDA) still works without torch
    torch = None
    Dataset = object


class NDWSDataset(Dataset):
    """Returns (x, y, valid) tensors for one tile. Optional random crop (train only)."""

    def __init__(self, split, data_dir=DEFAULT_DIR, crop_size=None, channels=None, seed=0,
                 *, include_spread_area=False, east_west_flip=False, include_far_spread=False,
                 fire_feature_mode=None, translate_pixels=0):
        self.split, self.data_dir, self.crop = split, data_dir, crop_size
        self.seed, self._rng, self._flip_rng = seed, None, None
        self.stats = load_stats(data_dir)
        self.channels = list(range(N_CHANNELS)) if channels is None else list(channels)
        self.include_spread_area = include_spread_area or include_far_spread
        self.include_far_spread = include_far_spread
        self.fire_feature_mode = fire_feature_mode
        self.east_west_flip = east_west_flip and split == "train"
        self.translate_pixels = translate_pixels if split == "train" else 0
        self._translate_rng = None
        self._x = self._y = None  # opened lazily so DataLoader workers do not copy the memmap
        self._len = len(np.load(Path(data_dir) / f"{split}_y.npy", mmap_mode="r"))

    def __len__(self):
        return self._len

    def _open(self):
        if self._x is None:
            self._x, self._y = load_split(self.split, self.data_dir)

    def __getitem__(self, i):
        self._open()
        raw = self._x[i]
        label = self._y[i]
        if self.translate_pixels:
            if self._translate_rng is None:
                worker = torch.utils.data.get_worker_info()
                self._translate_rng = np.random.default_rng([self.seed, worker.id if worker else 0, 2])
            shift = self._translate_rng.integers(-self.translate_pixels, self.translate_pixels + 1, size=2)
            if np.any(shift):
                raw, label = translate_tile(raw, label, *shift)
        distance = None
        if self.include_far_spread:
            distance = fire_distance(raw[PREV_FIRE_IDX])
            far_spread = np.isfinite(distance) & (distance > 5)
        features = fire_features(raw, self.fire_feature_mode, distance) if self.fire_feature_mode else None
        crop = self.crop and self.crop < SIZE
        if (crop or self.east_west_flip) and self._rng is None:
            info = torch.utils.data.get_worker_info()
            worker_seed = self.seed + (info.id if info else 0)
            self._rng = np.random.default_rng(worker_seed)
            self._flip_rng = np.random.default_rng([worker_seed, 1])
        if crop:
            r, c = self._rng.integers(0, SIZE - self.crop + 1, 2).tolist()
            raw = raw[:, r:r + self.crop, c:c + self.crop]
            label = label[r:r + self.crop, c:c + self.crop]
            if features is not None:
                features = features[:, r:r + self.crop, c:c + self.crop]
            if self.include_far_spread:
                far_spread = far_spread[r:r + self.crop, c:c + self.crop]
        if self.east_west_flip and self._flip_rng.random() < 0.5:
            raw, label = reflect_east_west(raw, label)
            if features is not None:
                features = features[:, :, ::-1]
                if self.fire_feature_mode == "distance_sectors":
                    features = features[[0, 1, 2, 4, 3, 6, 5, 8, 7, 10, 9]]
            if self.include_far_spread:
                far_spread = far_spread[:, ::-1]
        x = normalize(raw, self.stats)[self.channels]
        if features is not None:
            x = np.concatenate((x, features), axis=0)
        t, v = targets(label)
        batch_item = (torch.from_numpy(np.ascontiguousarray(x)),
                      torch.from_numpy(t)[None], torch.from_numpy(v)[None])
        if self.include_spread_area:
            batch_item = (*batch_item, torch.from_numpy(raw[PREV_FIRE_IDX] == 0)[None])
        if self.include_far_spread:
            batch_item = (*batch_item, torch.from_numpy(np.ascontiguousarray(far_spread))[None])
        return batch_item


def get_dataloaders(data_dir=DEFAULT_DIR, batch_size=64, num_workers=2, crop_size=None,
                    seed=42, include_test=False, channels=None, pin_memory=None,
                    *, include_spread_area=False, east_west_flip=False, include_far_spread=False,
                    fire_feature_mode=None, translate_pixels=0):
    """Build {'train', 'val'[, 'test']} DataLoaders.

    crop_size: random crop size for TRAIN only (e.g. 32); val/test always use full 64x64.
    channels:  list of channel indices to keep (input ablation), default all 12.
    seed:      makes shuffling and crops reproducible.
    include_spread_area: append a mask of pixels known to be unburned today.
    fire_feature_mode: append derived channels to the normalized model input.
    include_far_spread: append the spread-area mask and a distance-above-5 mask.
    """
    if torch is None:
        raise ImportError("PyTorch is required for get_dataloaders()")
    if type(translate_pixels) is not int or not 0 <= translate_pixels < SIZE:
        raise ValueError("translate_pixels must be an integer in [0, 64).")
    if translate_pixels and crop_size not in (None, SIZE):
        raise ValueError("Translation requires full-size tiles.")
    pin = torch.cuda.is_available() if pin_memory is None else pin_memory
    g = torch.Generator().manual_seed(seed)  # shuffling order
    # No worker_init_fn: crops use the dataset's own seeded generator, and everything
    # passed to workers must be picklable (Windows "spawn", Linux Python 3.14+ "forkserver").
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin,
                  persistent_workers=num_workers > 0)
    dataset_options = dict(data_dir=data_dir, channels=channels, include_spread_area=include_spread_area,
                           include_far_spread=include_far_spread, fire_feature_mode=fire_feature_mode)
    loaders = {
        "train": DataLoader(NDWSDataset("train", crop_size=crop_size, seed=seed, east_west_flip=east_west_flip,
                                        translate_pixels=translate_pixels, **dataset_options), shuffle=True,
                            drop_last=True, generator=g, **common),
        "val": DataLoader(NDWSDataset("val", **dataset_options), shuffle=False, **common),
    }
    if include_test:
        loaders["test"] = DataLoader(NDWSDataset("test", **dataset_options), shuffle=False, **common)
    return loaders
