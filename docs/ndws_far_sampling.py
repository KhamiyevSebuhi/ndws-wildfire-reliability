"""Increase exposure to far-positive tiles while holding training budget and loss fixed."""

from functools import partial
from itertools import islice
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.constants import PREV_FIRE_IDX
from src.data import load_split
from src.metrics import compute_metrics
from src.train import masked_spread_focal, train_epoch, validate
from .ndws_factor_attention import BATCH_SIZE, SEEDS, evaluate, spread_masks
from .ndws_far_diagnostics import observed_distance
from .ndws_persistence_spread_heads import at_recall
from .ndws_spatial_attention import LEARNING_RATE, OUT as CONTROL_ROOT, STEPS, SpatialUNet, batches, far_operating_point


OUT = Path("runs/ndws_far_sampling")
POSITIVES_PER_BATCH = 12


def stratified_batches(counts, seed):
    rng = np.random.default_rng(seed + 2000)
    positive = rng.permutation(np.flatnonzero(counts > 0))
    other = rng.permutation(np.flatnonzero(counts == 0))
    per_group = (POSITIVES_PER_BATCH, BATCH_SIZE - POSITIVES_PER_BATCH)
    if any(len(pool) < STEPS * n for pool, n in zip((positive, other), per_group, strict=True)):
        raise ValueError("Neither tile group can be exhausted during the matched training budget.")
    result = np.concatenate([pool[:STEPS * n].reshape(STEPS, n)
                             for pool, n in zip((positive, other), per_group, strict=True)], axis=1)
    return np.stack([rng.permutation(batch) for batch in result])


def exposure(indices, counts):
    selected = counts[indices]
    return {"tiles": int(selected.size), "unique_tiles": int(np.unique(indices).size),
            "fraction_far_positive_tiles": float((selected > 0).mean()), "far_positive_pixels": int(selected.sum())}


def describe_predictions(val, test, data):
    val_labels, val_new, val_far, test_labels, test_new, test_far = data
    point = far_operating_point(val, val_labels, val_far)
    test_far_metrics = compute_metrics(test, test_labels, valid=test_far, threshold=point["threshold"])
    return {
        "validation": {**evaluate(val, val_labels, val_new, val_far), "far_operating_point": point},
        "test": {**evaluate(test, test_labels, test_new, test_far), "far_at_validation_threshold": test_far_metrics,
                 "far_curve_at_30_precision": far_operating_point(test, test_labels, test_far),
                 "overall_curve_at_55_recall": at_recall(test, test_labels)},
    }


def averaged(rows):
    return {key: averaged([row[key] for row in rows]) if isinstance(value, dict) else mean(row[key] for row in rows)
            for key, value in rows[0].items() if key != "seed"}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires CUDA.")
    device = torch.device("cuda")
    amp = torch.cuda.is_bf16_supported()
    loss = partial(masked_spread_focal, spread_weight=1.0)
    raw_train, train_labels = load_split("train")
    distance = observed_distance(raw_train)
    far_counts = ((raw_train[:, PREV_FIRE_IDX] == 0) & (train_labels == 1)
                  & (distance > 5) & np.isfinite(distance)).sum(axis=(1, 2))
    del distance
    raw_val, val_labels = load_split("val")
    raw_test, test_labels = load_split("test")
    data = (val_labels, *spread_masks(raw_val, val_labels), test_labels, *spread_masks(raw_test, test_labels))
    original = json.loads((CONTROL_ROOT / "summary.json").read_text(encoding="utf-8"))
    if original["added_steps"] != STEPS or [r["seed"] for r in original["test"]["control"]["seeds"]] != list(SEEDS):
        raise ValueError("The saved control does not match the intended training budget and seeds.")
    report = {"steps": STEPS, "batch_size": BATCH_SIZE, "far_positive_tiles_per_batch": POSITIVES_PER_BATCH,
              "training_tile_far_positive_fraction": float((far_counts > 0).mean()),
              "models": {"uniform": {"seeds": []}, "far_positive": {"seeds": []}}}
    for seed in SEEDS:
        selected = stratified_batches(far_counts, seed)
        uniform = DataLoader(range(len(far_counts)), batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
                             generator=torch.Generator().manual_seed(seed + 2000))
        uniform_indices = torch.stack(list(islice(uniform, STEPS))).numpy()
        control = CONTROL_ROOT / "control" / f"seed_{seed}"
        output = OUT / f"seed_{seed}"
        output.mkdir(parents=True, exist_ok=True)
        checkpoint = output / "model.pt"
        if not (checkpoint.is_file() and all((output / f"{split}_scores.npy").is_file() for split in ("val", "test"))):
            torch.manual_seed(seed)
            model = SpatialUNet("control", seed).to(device)
            if checkpoint.is_file():
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            else:
                optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0001)
                print(f"Fine-tuning 75% far-positive batches, seed {seed}", flush=True)
                train_epoch(model, batches("train", seed, batch_sampler=selected.tolist()), optimizer, device, amp, loss)
                torch.save(model.state_dict(), checkpoint)
            for split, labels in (("val", val_labels), ("test", test_labels)):
                scores, _ = validate(model, batches(split), labels, device, amp, loss)
                np.save(output / f"{split}_scores.npy", scores)

        for mode, path, indices in (("uniform", control, uniform_indices), ("far_positive", output, selected)):
            val = np.load(path / "val_scores.npy", mmap_mode="r")
            test = np.load(path / "test_scores.npy", mmap_mode="r")
            row = {"seed": seed, "exposure": exposure(indices, far_counts), **describe_predictions(val, test, data)}
            if row["exposure"]["unique_tiles"] != STEPS * BATCH_SIZE:
                raise ValueError("The controlled training selection repeated a tile.")
            report["models"][mode]["seeds"].append(row)
            point = row["test"]["far_curve_at_30_precision"]
            print(f"{mode} seed {seed}: test AP-new {row['test']['ap_new']:.5f}, "
                  f"far recall at 30% precision {point['recall']:.3%}", flush=True)
        for item in report["models"].values():
            item["mean"] = averaged(item["seeds"])
        temp = OUT / "summary.tmp"
        temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temp.replace(OUT / "summary.json")


if __name__ == "__main__":
    main()
