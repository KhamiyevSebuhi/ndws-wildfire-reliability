"""Evaluate frozen terrain and land-cover models on the remaining WSTS+ 2023 events."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from functools import partial
from pathlib import Path

from .wsts_plus_external import fetch
from .wsts_static_environment_data import DATA as STATIC, WORKERS, extract_group
from .wsts_wind_replication import DATA as ORIGINAL, read_wind


YEAR = 2023
DATA = Path("data/raw/wsts_plus_2023_confirmation_wind")


def manifest_at(path):
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def verify_sample():
    previous, sample = manifest_at(ORIGINAL), manifest_at(DATA)
    prior_events, events = set(previous["sample"]), set(sample["sample"])
    expected_files = {f"{YEAR}_{name}" for name in events}
    paths = sorted(DATA.glob(f"{YEAR}_fire_*.npz"))
    if (previous["year"] != YEAR or sample["year"] != YEAR or prior_events & events
            or set(sample["excluded"]) != prior_events or len(sample["sample"]) != len(events)
            or len(events) != sample["eligible"] or len(prior_events | events) != previous["eligible"]
            or {path.stem for path in paths} != expected_files):
        raise ValueError("The confirmation sample must contain all remaining eligible 2023 events.")
    return sample, paths


def fetch_data():
    previous = manifest_at(ORIGINAL)
    if not (DATA / "manifest.json").is_file():
        fetch(year=YEAR, data_dir=DATA, read_extra=read_wind, excluded=set(previous["sample"]), sample_size=None)
    _, paths = verify_sample()
    STATIC.mkdir(parents=True, exist_ok=True)
    missing = [path for path in paths if not (STATIC / path.name).is_file()]
    if missing:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            worker = partial(extract_group, plus=True)
            list(pool.map(worker, (missing[i::WORKERS] for i in range(min(WORKERS, len(missing))))))


def evaluate(retained):
    import torch

    from .wsts_far_ranking import SEEDS, STEPS, evaluate_split, load_experiment_windows, save
    from .wsts_static_environment import OUT, TERRAIN_NAMES, environment_model, mask_other_group
    from .wsts_static_environment_data import COVER_CLASSES

    manifest, paths = verify_sample()
    variant = f"{retained}_only"
    reference = OUT / variant
    previous = json.loads((reference / "summary.json").read_text(encoding="utf-8"))
    terrain = list(TERRAIN_NAMES) if retained == "terrain" else []
    cover = list(COVER_CLASSES) if retained == "land_cover" else []
    if (previous["steps"] != STEPS or previous["terrain_channels"] != terrain
            or previous["land_cover_classes"] != cover
            or [row["seed"] for row in previous["splits"]["2023"]["pairs"]] != list(SEEDS)):
        raise ValueError(f"The saved variant does not match {variant}.")
    data = load_experiment_windows((YEAR,), len(paths), data_dir=DATA, wind_dir=DATA, static_dir=STATIC)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = evaluate_split("2023_confirmation", data, device, output=reference, variant=variant,
                            transform=partial(mask_other_group, retained=retained),
                            variant_model=environment_model)
    destination = reference / "test_2023_confirmation"
    destination.mkdir(parents=True, exist_ok=True)
    save({"manifest": manifest, "training_steps": STEPS, "primary_metric": "AP-new beyond 5 pixels from "
          "current fire with no fire in the same pixel in the preceding four days",
          "original_2023": previous["splits"]["2023"], "confirmation_2023": result}, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fetch", "evaluate"))
    parser.add_argument("--variant", choices=("land_cover", "terrain"), default="land_cover")
    args = parser.parse_args()
    if args.mode == "fetch":
        fetch_data()
    else:
        evaluate(args.variant)
