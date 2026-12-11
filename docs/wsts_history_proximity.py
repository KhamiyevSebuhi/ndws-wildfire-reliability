"""Test explicit distance to earlier fire and audit distant redetections."""

import json
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch.utils.data import DataLoader

from src.metrics import average_precision
from src.models.unet import UNET
from .wsts_history_far import DATA_2022, DATA_2023, SAMPLE_SIZE, SEEDS, far_mask, report_scores, target_point
from .wsts_history_far import OUT as HISTORY_OUT
from .wsts_temporal_pilot import describe, load_windows, predict, tensors, train_variant
from .wsts_wind_transfer import EXPANSION_SET, SOURCE_SETS, WIND, with_alignment


CONTROL = HISTORY_OUT / "wind_vector" / "expanded" / "steps_680"
OUT = Path("runs/wsts_history_proximity")
STEPS = 680


def past_fire(data):
    return np.any(data[0][:, 2:6] > 0, axis=1)


def add_proximity(data):
    inputs, targets, events = data
    inputs = inputs.copy()
    for tile, active in zip(inputs, past_fire(data), strict=True):
        if active.any():
            tile[-1] = 1 / (1 + distance_transform_edt(~active))
    return inputs, targets, events


def save(summary):
    temp = OUT / "summary.tmp"
    temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temp.replace(OUT / "summary.json")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to match the saved control models.")
    device = torch.device("cuda")
    amp = torch.cuda.is_bf16_supported()
    windows = [load_windows(years, count, data_dir=folder, wind_dir=WIND)
               for folder, years, count in (*SOURCE_SETS, EXPANSION_SET)]
    training = with_alignment(tuple(np.concatenate(fields) for fields in zip(*windows, strict=True)), False)
    sets = {"validation": with_alignment(load_windows((2018,), 12, wind_dir=WIND), False),
            "2022": with_alignment(load_windows((2022,), SAMPLE_SIZE, data_dir=DATA_2022, wind_dir=WIND), False),
            "2023": with_alignment(load_windows((2023,), SAMPLE_SIZE, data_dir=DATA_2023, wind_dir=DATA_2023), False)}
    prior = json.loads((CONTROL / "summary.json").read_text(encoding="utf-8"))
    if (prior["train"], prior["steps"], prior["batch_size"]) != (describe(training), STEPS, 8):
        raise ValueError("The control must match the training set and optimizer budget.")
    region = {split: far_mask(data) for split, data in sets.items()}
    subdivisions = {split: {"observed_in_previous_four_days": region[split] & past_fire(data),
                            "unobserved_in_previous_four_days": region[split] & ~past_fire(data)}
                    for split, data in sets.items()}
    summary = {"steps": STEPS, "data": {split: {**describe(data), "far_groups": {
        name: {"pixels": int(mask.sum()), "positive": int((data[1][mask] == 1).sum())}
        for name, mask in subdivisions[split].items()}} for split, data in sets.items()}, "models": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    save(summary)
    print(json.dumps({split: info["far_groups"] for split, info in summary["data"].items()}), flush=True)
    model_factory = partial(UNET, in_channels=10, features=(16, 32, 64))
    for mode in ("control", "past_proximity"):
        inputs = sets if mode == "control" else {split: add_proximity(data) for split, data in sets.items()}
        train = training if mode == "control" else add_proximity(training)
        loaders = {split: DataLoader(tensors(data[0], data[1], 5), batch_size=8) for split, data in inputs.items()}
        rows = []
        for seed in SEEDS:
            folder = CONTROL / "5_day" / f"seed_{seed}" if mode == "control" else OUT / mode / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            weights, val_path = folder / "5_day.pt", folder / "5_day_scores.npy"
            if mode != "control" and not (weights.is_file() and val_path.is_file()):
                print(f"Training past-fire proximity, seed {seed}", flush=True)
                train_variant(5, train, inputs["validation"], device, seed=seed, out=folder, max_steps=STEPS,
                              model_factory=model_factory)
            model = model_factory().to(device)
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            val = np.load(val_path, mmap_mode="r")
            threshold = target_point(val, sets["validation"][1], region["validation"])["threshold"]
            row = {"seed": seed}
            for split, data in sets.items():
                if split == "validation":
                    scores = val
                elif mode == "control":
                    scores = np.load(folder / f"test_{split}_scores.npy", mmap_mode="r")
                else:
                    scores = predict(model, loaders[split], device, amp)
                    np.save(folder / f"test_{split}_scores.npy", scores)
                metrics = report_scores(scores, data, region[split], threshold)
                metrics["far_group_ap"] = {name: average_precision(scores[mask], data[1][mask] == 1)
                                           for name, mask in subdivisions[split].items()}
                row[split] = metrics
                print(f"{mode} {seed} {split}: far AP {metrics['far_ap_new']:.5f}", flush=True)
            rows.append(row)
        summary["models"][mode] = {"seeds": rows, "mean": {
            split: {**{key: mean(row[split][key] for row in rows) for key in
                       ("ap_new", "far_ap_new", "far_top_1pct_recall", "far_top_1pct_precision")},
                    "far_group_ap": {name: mean(row[split]["far_group_ap"][name] for row in rows)
                                     for name in subdivisions[split]}}
            for split in sets
        }}
        save(summary)


if __name__ == "__main__":
    main()
