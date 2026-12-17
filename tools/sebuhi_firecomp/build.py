"""Build an experimental NDWS-format dataset with supplemental FireComp train tiles."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from src.constants import INPUT_CHANNELS

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(ndws, firecomp, output, expected_firecomp=7532):
    if output.exists():
        raise FileExistsError(output)
    source_x = np.load(ndws / "train_x.npy", mmap_mode="r")
    source_y = np.load(ndws / "train_y.npy", mmap_mode="r")
    stats = json.loads((ndws / "stats.json").read_text())
    channels = stats["channels"]
    if channels != INPUT_CHANNELS:
        raise ValueError("NDWS stats do not match the project channel order")
    fire_index = channels.index("PrevFireMask")
    required_bytes = source_x.nbytes + source_y.nbytes + expected_firecomp * (12 * 4 + 1) * 64**2
    for name in ("val_x.npy", "val_y.npy"):
        validation = np.load(ndws / name, mmap_mode="r")
        if validation.shape != ((1877, 12, 64, 64) if name == "val_x.npy" else (1877, 64, 64)):
            raise ValueError(f"Unexpected validation shape in {name}")
    required_bytes += sum((ndws / name).stat().st_size for name in ("val_x.npy", "val_y.npy"))
    if shutil.disk_usage(output.parent).free < required_bytes + 1024**3:
        raise ValueError("Insufficient disk space for mixed arrays")
    with np.load(firecomp) as archive:
        current, target = archive["current"], archive["target"]
        dates = archive["date"]
    if (source_x.shape != (14979, 12, 64, 64) or source_y.shape != (14979, 64, 64)
            or current.shape != (expected_firecomp, 64, 64) or target.shape != current.shape
            or dates.shape != (expected_firecomp,)
            or np.any(dates < "2021-01-01")
            or not np.isin(current, [-1, 0, 1]).all()
            or not np.isin(target, [-1, 0, 1]).all()):
        raise ValueError("Unexpected data shape, dates or labels")

    output.mkdir()
    combined = len(source_x) + len(current)
    x = np.lib.format.open_memmap(output / "train_x.npy", mode="w+", dtype="float32",
                                 shape=(combined, 12, 64, 64))
    y = np.lib.format.open_memmap(output / "train_y.npy", mode="w+", dtype="int8",
                                 shape=(combined, 64, 64))
    for start in range(0, len(source_x), 64):
        stop = min(start + 64, len(source_x))
        x[start:stop], y[start:stop] = source_x[start:stop], source_y[start:stop]
    neutral = [stats["stats"][channel]["mean"] for channel in channels]
    # The project's normalizer interprets 0 K as missing weather. The derived
    # wind channels also check this sentinel before calculating alignment.
    neutral[channels.index("tmmx")] = 0
    for start in range(0, len(current), 64):
        stop = min(start + 64, len(current))
        batch = x[len(source_x) + start:len(source_x) + stop]
        batch[:] = np.asarray(neutral)[None, :, None, None]
        batch[:, fire_index] = current[start:stop]
    y[len(source_x):] = target
    x.flush()
    y.flush()
    for name in ("val_x.npy", "val_y.npy", "stats.json"):
        shutil.copyfile(ndws / name, output / name)
        if digest(ndws / name) != digest(output / name):
            raise ValueError(f"Copy mismatch: {name}")
    write_metadata(output, firecomp, channels, len(source_x), dates)


def write_metadata(output, firecomp, channels, ndws_count, dates):
    firecomp_count = len(dates)
    meta = {"experiment": "NDWS plus FireComp fire masks with neutral environment",
            "splits": {"train": {"n": ndws_count + firecomp_count, "ndws": ndws_count,
                                 "firecomp": firecomp_count},
                       "val": {"n": len(np.load(output / "val_y.npy", mmap_mode="r"))}},
            "firecomp_dates": [min(dates.tolist()), max(dates.tolist())],
            "train_order": ["NDWS", "FireComp"], "channels": channels,
            "firecomp_measured_input": ["PrevFireMask"],
            "firecomp_archive_sha256": digest(firecomp)}
    (output / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ndws", type=Path, required=True)
    parser.add_argument("--firecomp", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-firecomp", type=int, choices=(7532, 17973), required=True)
    args = parser.parse_args()
    build(args.ndws, args.firecomp, args.output, args.expected_firecomp)
