"""Write small FAKE NDWS-style TFRecords (same feature names and file names) for testing.

    python -m src.fake_data --out data/raw_fake --tiles 64
    python -m src.prepare_data --raw-dir data/raw_fake --out-dir data/processed_fake --notes data/processed_fake/notes.md

Never use this for results: the values are random. It exists so the pipeline
(and Sənan's training code) can be tested before / without the real download.
"""

import argparse
from pathlib import Path

import numpy as np

from .constants import INPUT_CHANNELS, SIZE, SPLIT_FILE_KEYS, TARGET, WEATHER_CHANNELS
from .tfrecord_io import write_examples

RANGES = {"elevation": (0, 3000), "th": (0, 360), "vs": (0, 10), "tmmn": (260, 295), "tmmx": (275, 315),
          "sph": (0.001, 0.015), "pr": (0, 20), "pdsi": (-6, 6), "NDVI": (-2000, 9000),
          "population": (0, 500), "erc": (0, 100)}


def _blob(rng, n_blobs, radius):
    yy, xx = np.mgrid[:SIZE, :SIZE]
    m = np.zeros((SIZE, SIZE), bool)
    for _ in range(n_blobs):
        cy, cx = rng.integers(8, SIZE - 8, 2)
        m |= (yy - cy) ** 2 + (xx - cx) ** 2 <= rng.integers(1, radius) ** 2
    return m


def fake_example(rng):
    ex = {k: rng.uniform(lo, hi, (SIZE, SIZE)).astype(np.float32) for k, (lo, hi) in RANGES.items()}
    prev = _blob(rng, rng.integers(1, 3), 6)
    grow = _blob(rng, 1, 3) | np.roll(prev, int(rng.integers(-2, 3)), axis=int(rng.integers(0, 2)))
    nxt = (prev & (rng.random(prev.shape) < 0.7)) | (grow & (rng.random(prev.shape) < 0.5))
    tgt = nxt.astype(np.float32)
    tgt[rng.random(tgt.shape) < 0.01] = -1          # unknown pixels
    prevf = prev.astype(np.float32)
    prevf[rng.random(prevf.shape) < 0.005] = -1
    ex["PrevFireMask"], ex[TARGET] = prevf, tgt
    if rng.random() < 0.2:  # like the real data: weather missing (all 0) in a block of pixels
        r, c = rng.integers(0, SIZE - 6, 2)
        for k in WEATHER_CHANNELS:
            ex[k][r:r + 6, c:c + 6] = 0.0
    assert set(ex) == set(INPUT_CHANNELS + [TARGET])
    return ex


def write_fake(out_dir, tiles=64, seed=0, files_per_split=2):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sizes = {"train": tiles, "val": max(tiles // 4, 4), "test": max(tiles // 4, 4)}
    for split, n in sizes.items():
        per = np.array_split(np.arange(n), files_per_split)
        for j, part in enumerate(per):
            write_examples(out_dir / f"next_day_wildfire_spread_{SPLIT_FILE_KEYS[split]}_{j:02d}.tfrecord",
                           [fake_example(rng) for _ in part])
    return sizes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/raw_fake")
    p.add_argument("--tiles", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    print(write_fake(a.out, a.tiles, a.seed))
