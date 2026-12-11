"""Measure frozen NDWS model sensitivity to removing individual factor groups."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from src.constants import INPUT_CHANNELS
from src.data import get_dataloaders, load_split
from src.models.factor_attention import FactorFusionUNet
from .ndws_factor_attention import BATCH_SIZE, OUT as TRAIN_OUT, SEEDS, evaluate, spread_masks
from .wsts_temporal_pilot import predict


STEPS = 1020
MODELS = ("concat", "attention")
GROUPS = {"wind": ("th", "vs"), "temperature": ("tmmn", "tmmx"), "humidity": ("sph",),
          "vegetation": ("NDVI",), "terrain": ("elevation",)}
TERRAIN_SPATIAL = {"tile_height_mean": ("elevation",), "height_rotated_180": ("elevation",)}
SOURCE = TRAIN_OUT / f"steps_{STEPS}"
OUT = Path("runs/ndws_factor_ablation")


def perturb_factor(batches, indexes, group):
    for inputs, *_ in batches:
        if group == "tile_height_mean":
            inputs[:, indexes] = inputs[:, indexes].mean(dim=(-2, -1), keepdim=True)
        elif group == "height_rotated_180":
            inputs[:, indexes] = inputs[:, indexes].flip((-2, -1))
        else:
            inputs[:, indexes] = 0
        yield inputs, None


def measure(split, groups, device, amp):
    inputs, labels = load_split(split)
    eligible, far = spread_masks(inputs, labels)
    loader = get_dataloaders(batch_size=BATCH_SIZE, num_workers=0,
                             include_test=split == "test")[split]
    report = {"tiles": len(labels), "models": {}}
    for mode in MODELS:
        records = {group: [] for group in groups}
        for seed in SEEDS:
            folder = SOURCE / mode / f"seed_{seed}"
            model = FactorFusionUNet(mode).to(device)
            model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
            score_path = folder / f"{split}_scores.npy"
            original = np.load(score_path, mmap_mode="r")
            if original.shape != labels.shape:
                raise ValueError(f"Stored predictions in {score_path} do not match the {split} split.")
            baseline = evaluate(original, labels, eligible, far)
            for group, channels in groups.items():
                indexes = [INPUT_CHANNELS.index(channel) for channel in channels]
                scores = predict(model, perturb_factor(loader, indexes, group), device, amp)
                masked = evaluate(scores, labels, eligible, far)
                delta = {key: masked[key] - baseline[key] for key in baseline}
                records[group].append({"seed": seed, "baseline": baseline, "masked": masked, "delta": delta})
                print(f"{split} {mode} seed {seed}, {group}: AP-new {delta['ap_new']:+.5f}, "
                      f"far hits {delta['far_top_1pct_hits']:+d}", flush=True)
        report["models"][mode] = {group: {"seeds": rows, "mean_delta": {
            key: mean(row["delta"][key] for row in rows) for key in rows[0]["delta"]
        }} for group, rows in records.items()}
    return report


def save(report, name="summary"):
    temp = OUT / f"{name}.tmp"
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(OUT / f"{name}.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--test-group", choices=GROUPS, help="Evaluate a single specified factor on test.")
    options.add_argument("--terrain-spatial", action="store_true", help="Keep per-tile elevation levels and change alignment.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to match the saved reference predictions.")
    device = torch.device("cuda")
    amp = torch.cuda.is_bf16_supported()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.terrain_spatial:
        report = {"steps": STEPS, "factor": "terrain", "interventions": TERRAIN_SPATIAL}
        for split in ("val", "test"):
            report[split] = measure(split, TERRAIN_SPATIAL, device, amp)
            save(report, "terrain_spatial")
        return
    if args.test_group:
        group = args.test_group
        report = {"steps": STEPS, "factor": group, "channels": GROUPS[group],
                  "replacement": "zero after train-stat normalization",
                  "test": measure("test", {group: GROUPS[group]}, device, amp)}
        save(report, f"test_{group}")
        return
    validation = measure("val", GROUPS, device, amp)
    sensitivity = validation["models"]["attention"]
    selected = min(sensitivity, key=lambda group: (sensitivity[group]["mean_delta"]["far_top_1pct_hits"],
                                                  sensitivity[group]["mean_delta"]["ap_new"]))
    report = {"steps": STEPS, "groups": GROUPS, "replacement": "zero after train-stat normalization",
              "validation": validation, "test_factor_chosen_on_validation": selected}
    save(report)
    print(f"Selected on validation for the test check: {selected}", flush=True)
    report["test"] = measure("test", {selected: GROUPS[selected]}, device, amp)
    save(report)


if __name__ == "__main__":
    main()
