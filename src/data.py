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


try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # numpy-only use (EDA) still works without torch
    torch = None
    Dataset = object


class NDWSDataset(Dataset):
    """Returns (x, y, valid) tensors for one tile. Optional random crop (train only)."""

    def __init__(self, split, data_dir=DEFAULT_DIR, crop_size=None, channels=None, seed=0):
        self.split, self.data_dir, self.crop = split, data_dir, crop_size
        self.seed, self._rng = seed, None
        self.stats = load_stats(data_dir)
        self.channels = list(range(N_CHANNELS)) if channels is None else list(channels)
        self._x = self._y = None  # opened lazily so DataLoader workers do not copy the memmap
        self._len = len(np.load(Path(data_dir) / f"{split}_y.npy", mmap_mode="r"))

    def __len__(self):
        return self._len

    def _open(self):
        if self._x is None:
            self._x, self._y = load_split(self.split, self.data_dir)

    def __getitem__(self, i):
        self._open()
        x = normalize(self._x[i], self.stats)[self.channels]
        t, v = targets(self._y[i])
        if self.crop and self.crop < SIZE:
            if self._rng is None:  # one generator per worker: seed + worker id -> reproducible crops
                info = torch.utils.data.get_worker_info()
                self._rng = np.random.default_rng(self.seed + (info.id if info else 0))
            r, c = self._rng.integers(0, SIZE - self.crop + 1, 2).tolist()
            x = x[:, r:r + self.crop, c:c + self.crop]
            t, v = t[r:r + self.crop, c:c + self.crop], v[r:r + self.crop, c:c + self.crop]
        return (torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(np.ascontiguousarray(t))[None],
                torch.from_numpy(np.ascontiguousarray(v))[None])


def get_dataloaders(data_dir=DEFAULT_DIR, batch_size=64, num_workers=2, crop_size=None,
                    seed=42, include_test=False, channels=None, pin_memory=None):
    """Build {'train', 'val'[, 'test']} DataLoaders.

    crop_size: random crop size for TRAIN only (e.g. 32); val/test always use full 64x64.
    channels:  list of channel indices to keep (input ablation), default all 12.
    seed:      makes shuffling and crops reproducible.
    """
    if torch is None:
        raise ImportError("PyTorch is required for get_dataloaders()")
    pin = torch.cuda.is_available() if pin_memory is None else pin_memory
    g = torch.Generator().manual_seed(seed)  # shuffling order
    # No worker_init_fn: crops use the dataset's own seeded generator, and everything
    # passed to workers must be picklable (Windows "spawn", Linux Python 3.14+ "forkserver").
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin,
                  persistent_workers=num_workers > 0)
    loaders = {
        "train": DataLoader(NDWSDataset("train", data_dir, crop_size, channels, seed), shuffle=True,
                            drop_last=True, generator=g, **common),
        "val": DataLoader(NDWSDataset("val", data_dir, None, channels), shuffle=False, **common),
    }
    if include_test:
        loaders["test"] = DataLoader(NDWSDataset("test", data_dir, None, channels), shuffle=False, **common)
    return loaders
