"""Add a ranking loss for distant pixels with no fire in the previous four days."""

from functools import partial
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.metrics import average_precision
from src.models.unet import UNET
from .wsts_history_far import DATA_2022, DATA_2023, far_mask, save
from .wsts_history_proximity import CONTROL, SAMPLE_SIZE, SEEDS, STEPS, past_fire
from .wsts_history_proximity_holdout import DATA as DATA_2016, RESULTS as PREVIOUS_2016
from .wsts_temporal_pilot import describe, load_windows, predict, tensors, train_variant
from .wsts_wind_transfer import EXPANSION_SET, SOURCE_SETS, WIND


OUT = Path("runs/wsts_far_ranking")
RANK_WEIGHT = 0.1
HARD_NEGATIVE_FRACTION = 0.01
MODEL = partial(UNET, in_channels=10, features=(16, 32, 64))


def ranking_loss(logits, labels, inputs):
    primary = (labels != -1) & (inputs[:, 1] < 1 / 6) & ~(inputs[:, 2:6] > 0).any(dim=1)
    scores = logits.float()
    positive = scores[primary & (labels == 1)]
    negative = scores[primary & (labels == 0)]
    if not positive.numel() or not negative.numel():
        return scores.new_zeros(())
    count = math.ceil(negative.numel() * HARD_NEGATIVE_FRACTION)
    reference = negative.topk(count, sorted=False).values.mean()
    return RANK_WEIGHT * F.softplus(reference - positive).mean()


def evaluate_split(split, data, device, *, output, variant, transform, variant_model):
    inputs, labels, _ = data
    primary = far_mask(data) & ~past_fire(data)
    positives = int((labels[primary] == 1).sum())
    if not positives:
        raise ValueError(f"No primary-region positives in {split}.")
    loaders = {"control": DataLoader(tensors(inputs[:, :10], labels, 5), batch_size=8)}
    if split != "validation":
        variant_inputs = inputs if transform is None else transform(data)[0]
        loaders[variant] = DataLoader(tensors(variant_inputs, labels, 5), batch_size=8)
    amp = torch.cuda.is_bf16_supported()
    pairs = []
    for seed in SEEDS:
        folders = {"control": CONTROL / "5_day" / f"seed_{seed}",
                   variant: output / f"seed_{seed}"}
        row = {"seed": seed}
        for name, folder in folders.items():
            if split == "validation":
                scores = np.load(folder / "5_day_scores.npy", mmap_mode="r")
            elif name == "control" and split in ("2022", "2023"):
                scores = np.load(folder / f"test_{split}_scores.npy", mmap_mode="r")
            else:
                model = (MODEL if name == "control" else variant_model)().to(device)
                model.load_state_dict(torch.load(folder / "5_day.pt", map_location="cpu", weights_only=True))
                scores = predict(model, loaders[name], device, amp)
            if scores.shape != labels.shape or not np.isfinite(scores).all():
                raise ValueError(f"Invalid predictions for {split}, {name}, seed {seed}.")
            valid = labels != -1
            row[name] = {"primary_ap_new": average_precision(scores[primary], labels[primary] == 1),
                         "overall_ap_new": average_precision(scores[valid], labels[valid] == 1)}
        row["primary_delta"] = row[variant]["primary_ap_new"] - row["control"]["primary_ap_new"]
        pairs.append(row)
        print(f"{split}, seed {seed}: {row['control']['primary_ap_new']:.6f} -> "
              f"{row[variant]['primary_ap_new']:.6f}", flush=True)
    return {"data": describe(data), "primary_pixels": int(primary.sum()), "primary_positives": positives,
            "pairs": pairs, "mean_delta": mean(row["primary_delta"] for row in pairs),
            "mean": {name: {key: mean(row[name][key] for row in pairs) for key in pairs[0][name]}
                     for name in folders}}


def load_experiment_windows(years, count, *, data_dir=None, wind_dir=WIND, static_dir=None, environment=None,
                            vegetation_dir=None):
    data = load_windows(years, count, data_dir=data_dir, wind_dir=wind_dir, static_dir=static_dir,
                        environment=environment, vegetation_dir=vegetation_dir)
    data[0][:, 9] = 0
    return data


def run_comparison(output, variant, settings, *, transform=None, extra_objective=None,
                   variant_model=MODEL, static_dir=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to match control training.")
    device = torch.device("cuda")
    load = partial(load_experiment_windows, static_dir=static_dir)
    windows = [load(years, count, data_dir=folder)
               for folder, years, count in (*SOURCE_SETS, EXPANSION_SET)]
    training = tuple(np.concatenate(fields) for fields in zip(*windows, strict=True))
    del windows
    validation = load((2018,), 12)
    control = json.loads((CONTROL / "summary.json").read_text(encoding="utf-8"))
    if (control["train"], control["data"]["validation"]["windows"], control["steps"], control["batch_size"]) != (
        describe(training), len(validation[1]), STEPS, 8
    ):
        raise ValueError("The experiment must match the baseline training set and budget.")
    summary = {"train": describe(training), "steps": STEPS, **settings, "splits": {}}
    if transform is not None:
        training, validation = transform(training), transform(validation)
    for seed in SEEDS:
        folder = output / f"seed_{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Training {variant}, seed {seed}", flush=True)
        train_variant(5, training, validation, device, seed=seed, out=folder, max_steps=STEPS,
                      model_factory=variant_model, extra_objective=extra_objective)
    del training
    summary["splits"]["validation"] = evaluate_split("validation", validation, device,
                                                      output=output, variant=variant, transform=transform,
                                                      variant_model=variant_model)
    del validation
    for year, source, wind_dir in ((2016, DATA_2016, DATA_2016), (2022, DATA_2022, WIND),
                                  (2023, DATA_2023, DATA_2023)):
        data = load((year,), SAMPLE_SIZE, data_dir=source, wind_dir=wind_dir)
        summary["splits"][str(year)] = evaluate_split(str(year), data, device,
                                                    output=output, variant=variant, transform=transform,
                                                    variant_model=variant_model)
        del data
    previous = json.loads((PREVIOUS_2016 / "summary.json").read_text(encoding="utf-8"))
    current = summary["splits"]["2016"]
    if previous["test"] != current["data"] or previous["primary_pixels"] != current["primary_pixels"] or any(
        a["seed"] != b["seed"] or not math.isclose(a["control"]["primary_ap_new"], b["control"]["primary_ap_new"],
                                                 rel_tol=1e-5)
        for a, b in zip(previous["seeds"], current["pairs"], strict=True)
    ):
        raise ValueError("The 2016 baseline did not reproduce the previous evaluation.")
    save(summary, output)


def main():
    run_comparison(OUT, "ranking", {"rank_weight": RANK_WEIGHT, "hard_negative_fraction": HARD_NEGATIVE_FRACTION},
                   extra_objective=ranking_loss)


if __name__ == "__main__":
    main()
