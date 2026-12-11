"""Test a fire-relative wind channel on a separate WSTS+ year."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from functools import partial
from pathlib import Path
from statistics import mean
import zipfile

import numpy as np

from .wsts_archive import ARCHIVE_SIZE, CURVE_48, CURVE_96, ROOT, URL, RangeReader, selected_rasters
from .wsts_plus_external import ARCHIVE_SIZE as PLUS_SIZE, DATA as PLUS_DATA, URL as PLUS_URL, session


WIND = ROOT / "same_day_wind"
OUT = Path("runs/wsts_wind_transfer")
SOURCE_SETS = ((ROOT, (2019, 2021), 24), (CURVE_48, (2019, 2021), 24))
EXPANSION_SET = (CURVE_96, (2019, 2021), 48)
VALIDATION = (ROOT, (2018,), 12)
TEST = (PLUS_DATA, (2022,), 24)
STEPS = 340
SEEDS = (42, 43, 44)


def source_paths(folder, years, count):
    paths = sorted(path for year in years for path in folder.glob(f"{year}_fire_*.npz"))
    if len(paths) != count:
        raise ValueError(f"{folder} has {len(paths)} events for {years}, expected {count}.")
    return paths


def encode_wind(speed, bearing):
    """Get scaled signed wind components in the tile's row and column directions."""
    valid = np.isfinite(speed) & (speed >= 0) & (speed <= 100) & (bearing >= 0) & (bearing <= 360)
    angle = np.deg2rad(np.where(valid, bearing, 0))
    strength = np.where(valid, np.minimum(speed, 20) / 10, 0)
    return np.stack((strength * np.cos(angle), -strength * np.sin(angle), valid))


def with_alignment(data, enabled):
    if enabled:
        return data
    x = data[0].copy()
    x[:, -1] = 0
    return x, data[1], data[2]


def headline(score):
    return {"ap_new": score["ap_new"], "event_ap_new": score["mean_positive_event_ap_new"],
            "top_1pct_precision": score["top_1pct"]["precision"],
            "far_top_1pct_hits": score["far_top_1pct"]["hits"]}


def fetch_group(paths, *, plus=False):
    url, size = (PLUS_URL, PLUS_SIZE) if plus else (URL, ARCHIVE_SIZE)
    prefix = "WSTSPlus/" if plus else ""
    with session() as client:
        reader = RangeReader(client, url=url, size=size)
        with zipfile.ZipFile(reader) as archive:
            for path in paths:
                target = WIND / path.name
                if target.is_file():
                    continue
                with np.load(path) as event:
                    dates, fire = event["dates"], event["fire"]
                witnesses = [i for i in range(4, len(dates) - 1) if fire[i].any()]
                year, name = path.stem.split("_", 1)
                entries = {f"{prefix}{year}/{name}/{dates[i]}.tif": i for i in witnesses}
                images = np.zeros((len(fire), 3, *fire.shape[-2:]), dtype=np.float32)
                for item, raster in selected_rasters(reader, archive, [archive.getinfo(key) for key in entries]):
                    i = entries[item.filename]
                    active = raster.read(23)
                    if raster.count != 23 or not np.array_equal(np.isfinite(active) & (active > 0), fire[i]):
                        raise ValueError(f"Fire-mask alignment failed for {item.filename}.")
                    speed, bearing = raster.read([7, 8], masked=True, out_dtype="float32").filled(np.nan)
                    images[i] = encode_wind(speed, bearing)
                temp = target.with_suffix(".tmp")
                with temp.open("wb") as file:
                    np.savez_compressed(file, wind=images, dates=dates)
                temp.replace(target)
                print(f"{path.stem}: wind on {len(witnesses)} days", flush=True)


def fetch(*, expanded=False):
    WIND.mkdir(parents=True, exist_ok=True)
    if expanded:
        paths = source_paths(*EXPANSION_SET)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch_group, (paths[i::4] for i in range(4))))
        return
    original = [path for spec in (*SOURCE_SETS, VALIDATION) for path in source_paths(*spec)]
    external = source_paths(*TEST)
    with ThreadPoolExecutor(max_workers=7) as pool:
        jobs = [pool.submit(fetch_group, original[i::4]) for i in range(4)]
        jobs.extend(pool.submit(fetch_group, external[i::3], plus=True) for i in range(3))
        for job in jobs:
            job.result()


def train_and_evaluate():
    import torch
    from torch.utils.data import DataLoader

    from src.models.unet import UNET
    from .wsts_learning_curve import score_predictions
    from .wsts_temporal_pilot import describe, load_windows, predict, tensors, train_variant

    def load(spec):
        folder, years, count = spec
        source_paths(*spec)
        return load_windows(years, count, data_dir=folder, wind_dir=WIND)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training comparison.")
    device = torch.device("cuda")
    amp = torch.cuda.is_bf16_supported()
    model_factory = partial(UNET, in_channels=10, features=(16, 32, 64))
    training = tuple(np.concatenate(items) for items in zip(*(load(spec) for spec in SOURCE_SETS), strict=True))
    validation, test = load(VALIDATION), load(TEST)
    wind_coverage = {name: float(data[0][:, 8].mean()) for name, data in
                     (("train", training), ("validation", validation), ("test_2022", test))}
    summary = {"steps": STEPS, "train": describe(training), "validation": describe(validation),
               "test_2022": describe(test), "wind_coverage": wind_coverage, "models": {}}
    print(json.dumps({"train": summary["train"], "test_2022": summary["test_2022"],
                      "wind_coverage": wind_coverage}), flush=True)
    for name in ("wind", "wind_alignment"):
        enabled = name == "wind_alignment"
        train_data, val_data, test_data = (with_alignment(data, enabled) for data in (training, validation, test))
        test_loader = DataLoader(tensors(test_data[0], test_data[1], 5), batch_size=8)
        rows = []
        for seed in SEEDS:
            run = OUT / name / f"seed_{seed}"
            run.mkdir(parents=True, exist_ok=True)
            checkpoint = run / "5_day.pt"
            val_scores = run / "5_day_scores.npy"
            if not (checkpoint.is_file() and val_scores.is_file()):
                print(f"Training {name}, seed {seed}", flush=True)
                train_variant(5, train_data, val_data, device, seed=seed, out=run, max_steps=STEPS,
                              model_factory=model_factory)
            model = model_factory().to(device)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            test_scores = predict(model, test_loader, device, amp)
            np.save(run / "test_2022_scores.npy", test_scores)
            row = {"seed": seed, "validation": headline(score_predictions(np.load(val_scores), val_data)),
                   "test_2022": headline(score_predictions(test_scores, test_data))}
            rows.append(row)
            print(f"{name}, seed {seed}: validation AP-new {row['validation']['ap_new']:.5f}; "
                  f"2022 AP-new {row['test_2022']['ap_new']:.5f}", flush=True)
        summary["models"][name] = {"seeds": rows, "mean": {
            split: {key: mean(row[split][key] for row in rows) for key in rows[0][split]}
            for split in ("validation", "test_2022")
        }}
        temp = OUT / "summary.tmp"
        temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temp.replace(OUT / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fetch", "evaluate"))
    parser.add_argument("--expanded", action="store_true", help="Fetch wind only for the additional 48 training events.")
    args = parser.parse_args()
    if args.expanded and args.mode != "fetch":
        parser.error("--expanded is only available in fetch mode")
    if args.mode == "fetch":
        fetch(expanded=args.expanded)
    else:
        train_and_evaluate()
