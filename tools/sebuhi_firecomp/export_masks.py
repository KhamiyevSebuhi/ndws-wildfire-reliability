"""Recreate the FireComp train-mask archives from the published next_day_v3 files."""
import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path

import h5py
import numpy as np

from .build import digest


VISIBLE_CODES = (3, 5, 7, 8, 9)
CELL_INDEX = np.floor((np.arange(256) + 0.5 - 128) * 0.375 + 32).astype(int)
KEEP = (CELL_INDEX >= 0) & (CELL_INDEX < 64)
CELLS = CELL_INDEX[KEEP]
BINS = (64 * CELLS[:, None] + CELLS).ravel()
TOTAL = np.bincount(BINS, minlength=4096)
HASHES = {
    "splits/train.jsonl": "ade5d2312b342140ee7becfc80b185e54f14110578a5fc189f95e1b6b282b4f0",
    "splits/val.jsonl": "2eb4c1ff3d7ec5707c692385ffb53c767d5696d639284c8394ee2a3316ffd99b",
    "dataset_3.json": "0793d8ce765f8f4ca8b29e4ea9ba75318724d0f2e398f6c115507cbd15a7d046",
    "dataset_4.json": "21099385bb28ecdc4ebddb480927a75a264c1550ccac68f68928448c03bab77f",
    "dataset_3.h5": "91a262d7fd1d90b306ed683f0816b7f4b0513c166e54296175dc5996bdfcb29c",
    "dataset_4.h5": "ca851b614bee91a498f7f42b9bcaef6bf89b980bb85766073b23104cf7fb93e8",
}


def tile_key(row):
    return tuple(row[field] for field in ("fire_id", "dt", "xi", "yi", "lon", "lat"))


def split_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["fire_type"] == 0:
                yield row


def count_cells(mask):
    return np.bincount(BINS, weights=mask[np.ix_(KEEP, KEEP)].ravel(), minlength=4096)


def aggregate(fire, visible):
    positive = count_cells(fire & visible) > 0
    clear = count_cells(visible) == TOTAL
    return np.where(positive, 1, np.where(clear, 0, -1)).astype(np.int8).reshape(64, 64)


def export(source, output, expanded):
    plugin = find_spec("hdf5plugin")
    if plugin is None or plugin.origin is None:
        raise ImportError("Install hdf5plugin to read the upstream FireComp HDF5 files")
    h5py.h5pl.prepend(os.fsencode(Path(plugin.origin).parent / "plugins"))
    shards = (4, 3) if expanded else (4,)
    files = ["splits/train.jsonl", "splits/val.jsonl"]
    files.extend(f"dataset_{shard}.{ext}" for shard in shards for ext in ("json", "h5"))
    if output.exists():
        raise FileExistsError(output)
    for name in files:
        if digest(source / name) != HASHES[name]:
            raise ValueError(f"{name} differs from the published inputs used for the study")

    train = {tile_key(row) for row in split_rows(source / "splits/train.jsonl")}
    validation_ids = {row["fire_id"] for row in split_rows(source / "splits/val.jsonl")}
    seen = set()
    expected_sizes = {4: 7532, 3: 10441}
    current, target, fire_ids, dates = [], [], [], []
    for shard in shards:
        rows = json.loads((source / f"dataset_{shard}.json").read_text(encoding="utf-8"))
        selected = [
            row for row in rows
            if row["dt"] >= "2021-01-01" and row["fire_id"] not in validation_ids
            and tile_key(row) in train
        ]
        keys = {tile_key(row) for row in selected}
        if len(selected) != expected_sizes[shard] or len(keys) != len(selected) or seen & keys:
            raise ValueError(f"Invalid selection or a repeated metadata key in shard {shard}")
        seen.update(keys)
        with h5py.File(source / f"dataset_{shard}.h5", "r") as h5:
            for row in selected:
                group = h5[str(row["idx"])]
                today = np.isin(group["vnp14_t"][0], VISIBLE_CODES)
                tomorrow = np.isin(group["vnp14_t1"][0], VISIBLE_CODES)
                current.append(aggregate(group["cur_mask"][0] == 1, today))
                target.append(aggregate(group["next_mask"][0] == 1, today & tomorrow))
                fire_ids.append(row["fire_id"])
                dates.append(row["dt"])
        print(f"Exported {len(selected)} train tiles from shard {shard}", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, current=np.asarray(current), target=np.asarray(target),
                            fire_id=fire_ids, date=dates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Path to the upstream next_day_v3 directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expanded", action="store_true", help="Include shard 3 after shard 4")
    args = parser.parse_args()
    export(args.source, args.output, args.expanded)
