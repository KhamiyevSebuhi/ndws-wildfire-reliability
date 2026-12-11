"""Test daily VIIRS NDVI and EVI2 or their four-day changes on WSTS+ 2023."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import math
from pathlib import Path
import zipfile

from .wsts_archive import ARCHIVE_SIZE, URL, VEGETATION, RangeReader, extract_vegetation_paths
from .wsts_land_cover_confirmation import DATA as TEST_DATA, YEAR, verify_sample
from .wsts_plus_external import ARCHIVE_SIZE as PLUS_SIZE, URL as PLUS_URL, session
from .wsts_wind_transfer import EXPANSION_SET, SOURCE_SETS, VALIDATION, source_paths


OUT = Path("runs/wsts_daily_vegetation")
VARIANT = "daily_vegetation"
CHANGE_DATA = VEGETATION.with_name("vegetation_change_4d")
CHANGE_OUT = Path("runs/wsts_vegetation_change_4d")
DAYWISE_DATA = VEGETATION.with_name("vegetation_daily_history")
DAYWISE_OUT = Path("runs/wsts_vegetation_daywise_change")
LEVELS_AND_CHANGES_OUT = Path("runs/wsts_vegetation_levels_and_changes")
ATTENTION_OUT = Path("runs/wsts_vegetation_temporal_attention")
ATTENTION_CHANGES_OUT = Path("runs/wsts_vegetation_attention_with_changes")
WORKERS_PER_ARCHIVE = 6


def extract_group(paths, plus, destination, lag, daywise):
    url, size, prefix = (PLUS_URL, PLUS_SIZE, "WSTSPlus/") if plus else (URL, ARCHIVE_SIZE, "")
    with session() as client:
        reader = RangeReader(client, url=url, size=size)
        with zipfile.ZipFile(reader) as archive:
            extract_vegetation_paths(reader, archive, paths, prefix=prefix, destination=destination, lag=lag,
                                     fill_history=daywise)


def fetch(destination=VEGETATION, lag=0, daywise=False):
    train_val = [path for spec in (*SOURCE_SETS, EXPANSION_SET, VALIDATION) for path in source_paths(*spec)]
    _, test = verify_sample()
    with ThreadPoolExecutor(max_workers=2 * WORKERS_PER_ARCHIVE) as pool:
        jobs = []
        for paths, plus in ((train_val, False), (test, True)):
            missing = [path for path in paths if not (destination / path.name).is_file()]
            print(f"Fetching vegetation for {len(missing)} events (lag={lag}, WSTS+={plus}).", flush=True)
            jobs.extend(pool.submit(extract_group, missing[i::WORKERS_PER_ARCHIVE], plus, destination, lag, daywise)
                        for i in range(min(len(missing), WORKERS_PER_ARCHIVE)))
        for job in jobs:
            job.result()


def compare(destination=VEGETATION, lag=0, daywise=False, levels=False, attention=False):
    import numpy as np
    import torch

    from .wsts_far_ranking import CONTROL, SEEDS, STEPS, evaluate_split, load_experiment_windows, save
    from .wsts_history_far import far_mask
    from .wsts_history_proximity import past_fire
    from .wsts_static_environment import OUT as STATIC_OUT, environment_model
    from .wsts_temporal_pilot import describe, train_variant

    manifest, paths = verify_sample()
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for comparison with the fixed training setup.")
    if attention:
        from .wsts_vegetation_attention import VegetationAttentionUNet, WIDTH

        if levels:
            output, variant, environment = (ATTENTION_CHANGES_OUT, "vegetation_attention_with_changes",
                                            "vegetation_levels_and_changes")
        else:
            output, variant, environment = ATTENTION_OUT, "vegetation_temporal_attention", "vegetation_history"
    elif levels:
        output, variant, environment = (LEVELS_AND_CHANGES_OUT, "vegetation_levels_and_changes",
                                        "vegetation_levels_and_changes")
    elif daywise:
        output, variant, environment = DAYWISE_OUT, "vegetation_daywise_change", "vegetation_daywise"
    else:
        output, variant = (CHANGE_OUT, "vegetation_change_4d") if lag else (OUT, VARIANT)
        environment = "vegetation"
    load = partial(load_experiment_windows, environment=environment, vegetation_dir=destination)
    windows = [load(years, count, data_dir=directory) for directory, years, count in (*SOURCE_SETS, EXPANSION_SET)]
    training = tuple(np.concatenate(field) for field in zip(*windows, strict=True))
    del windows
    validation = load(VALIDATION[1], VALIDATION[2], data_dir=VALIDATION[0])
    control = json.loads((CONTROL / "summary.json").read_text(encoding="utf-8"))
    if (control["train"], control["data"]["validation"]["windows"], control["steps"], control["batch_size"]) != (
        describe(training), len(validation[1]), STEPS, 8
    ):
        raise ValueError("The training and validation windows must match the saved baseline.")

    channels_per_pair = ("delta_NDVI", "delta_EVI2", "valid_both_dates")
    channels = list(channels_per_pair) if lag else ["NDVI", "EVI2", "valid_reflectance"]
    if daywise:
        channels = [f"{label}_t{end - 1:+d}_to_t{end:+d}" for end in range(-3, 1) for label in channels_per_pair]
    if levels or attention:
        level_channels = [f"{label}_t{day:+d}" for day in range(-4, 1)
                          for label in ("NDVI", "EVI2", "valid_reflectance")]
        channels = level_channels + channels if levels else level_channels
    model = (partial(VegetationAttentionUNet, include_changes=levels) if attention
             else partial(environment_model, extra=len(channels)))
    valid_channels = slice(-len(channels) + 2, None, 3) if daywise or attention else slice(-1, None)
    summary = {"manifest": manifest, "train": describe(training), "steps": STEPS,
               "channels": channels, "reflectance_day": "current_and_previous_four" if daywise or attention else "current",
               "train_reflectance_coverage": float(training[0][:, valid_channels].mean()), "splits": {}}
    if attention:
        summary["history_days"] = 4
        summary["temporal_attention"] = {"width": WIDTH, "query": "current vegetation, fire mask and distance",
                                         "missing_days": "masked before temporal softmax"}
        if levels:
            summary["difference_interval_days"] = 1
            summary["temporal_attention"]["changes"] = "appended to the later day's key and value inputs"
    elif daywise:
        summary["history_days"] = 4
        summary["difference_interval_days"] = 1
    else:
        summary["lag_days"] = lag
    for seed in SEEDS:
        folder = output / f"seed_{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Training {variant}, seed {seed}", flush=True)
        train_variant(5, training, validation, device, seed=seed, out=folder, max_steps=STEPS, model_factory=model)
    del training
    summary["splits"]["validation"] = evaluate_split("validation", validation, device, output=output, variant=variant,
                                                      transform=None, variant_model=model)
    del validation

    test = load((YEAR,), len(paths), data_dir=TEST_DATA, wind_dir=TEST_DATA)
    primary = far_mask(test) & ~past_fire(test)
    pair_valid = test[0][:, valid_channels].transpose(0, 2, 3, 1)[primary]
    summary["test_primary_reflectance_coverage"] = float(pair_valid.mean())
    if attention:
        levels_valid = pair_valid[:, :5]
        summary["test_primary_coverage_by_level_day"] = levels_valid.mean(axis=0, dtype=np.float64).tolist()
        summary["test_primary_any_day_coverage"] = float(np.any(levels_valid > 0, axis=1).mean())
    if daywise and (not attention or levels):
        daily_pairs = pair_valid[:, -4:]
        summary["test_primary_coverage_by_pair"] = daily_pairs.mean(axis=0, dtype=np.float64).tolist()
        summary["test_primary_all_pairs_coverage"] = float(np.all(daily_pairs > 0, axis=1).mean())
        if levels:
            summary["test_primary_coverage_by_level_day"] = pair_valid[:, :5].mean(axis=0, dtype=np.float64).tolist()
    result = evaluate_split("2023_confirmation", test, device, output=output, variant=variant, transform=None,
                            variant_model=model)
    stored = STATIC_OUT / "land_cover_only" / "test_2023_confirmation" / "summary.json"
    reference = json.loads(stored.read_text(encoding="utf-8"))
    previous = reference["confirmation_2023"]
    if reference["manifest"] != manifest or any(result[key] != previous[key]
                                                for key in ("data", "primary_pixels", "primary_positives")) or any(
        a["seed"] != b["seed"] or not math.isclose(a["control"]["primary_ap_new"],
                                                 b["control"]["primary_ap_new"], rel_tol=1e-5)
        for a, b in zip(result["pairs"], previous["pairs"], strict=True)
    ):
        raise ValueError("The held-out sample or its baseline scores differ from the earlier confirmation run.")
    summary["splits"]["2023_confirmation"] = result
    save(summary, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fetch", "compare"))
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--change", action="store_true", help="Use current minus four-days-earlier indices.")
    flags.add_argument("--daywise", action="store_true", help="Use the four adjacent daily changes.")
    flags.add_argument("--levels-and-changes", action="store_true",
                       help="Use all five daily index values and the four adjacent daily changes.")
    flags.add_argument("--temporal-attention", action="store_true",
                       help="Fuse the five daily index observations with masked temporal attention.")
    flags.add_argument("--attention-with-changes", action="store_true",
                       help="Include preceding daily changes in the five temporal attention inputs.")
    args = parser.parse_args()
    options = {"destination": CHANGE_DATA, "lag": 4} if args.change else {}
    if args.daywise or args.levels_and_changes or args.temporal_attention or args.attention_with_changes:
        options = {"destination": DAYWISE_DATA, "daywise": True}
    if args.mode == "fetch":
        fetch(**options)
    else:
        compare(**options, levels=args.levels_and_changes or args.attention_with_changes,
                attention=args.temporal_attention or args.attention_with_changes)
