"""Locate NDWS false alarms and test a validation-selected precision threshold."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.ndimage import distance_transform_edt

from src.constants import PREV_FIRE_IDX
from src.data import load_split
from src.metrics import _pr_curve, compute_metrics, scores_from_counts


MODEL = "cross_attention_slope_wind_1360"
SOURCE = Path("runs/ndws_terrain_features/alignment/slope_wind")
BENCHMARK = Path("results/huot_model_comparison/metrics.json")
OUT = Path("results/ndws_precision_diagnostics.json")
TARGET = 0.336
REGIONS = ("active_today", "new_within_1px", "new_1_to_5px", "new_over_5px",
           "no_observed_fire_tile", "unknown_today")


def group_pixels(raw):
    previous = raw[:, PREV_FIRE_IDX]
    groups = np.full(previous.shape, REGIONS.index("unknown_today"), dtype=np.uint8)
    for i, tile in enumerate(previous):
        active = tile == 1
        inactive = tile == 0
        if not active.any():
            groups[i, inactive] = REGIONS.index("no_observed_fire_tile")
            continue
        distance = distance_transform_edt(~active)
        groups[i, active] = 0
        groups[i, inactive & (distance <= 1)] = 1
        groups[i, inactive & (distance > 1) & (distance <= 5)] = 2
        groups[i, inactive & (distance > 5)] = 3
    return groups


def threshold_for_precision(scores, labels):
    valid = labels != -1
    precision, recall, thresholds = _pr_curve(scores[valid].astype(np.float64), labels[valid] == 1)
    candidates = np.flatnonzero(precision >= TARGET)
    if not candidates.size:
        raise ValueError("No validation threshold reaches the requested precision.")
    max_recall = recall[candidates].max()
    tied = candidates[recall[candidates] == max_recall]
    best = tied[np.argmax(precision[tied])]
    return float(thresholds[best]), float(precision[best]), float(recall[best])


def break_down(scores, labels, groups, threshold):
    valid = labels != -1
    alert = (scores >= threshold) & valid
    positive = labels == 1
    false_alerts = alert & ~positive
    n = len(REGIONS)
    hits = np.bincount(groups[alert & positive], minlength=n)
    false = np.bincount(groups[false_alerts], minlength=n)
    missed = np.bincount(groups[positive & ~alert], minlength=n)
    rows = {}
    for name, tp, fp, fn in zip(REGIONS, hits.tolist(), false.tolist(), missed.tolist(), strict=True):
        rows[name] = {"tp": tp, "fp": fp, "fn": fn, **scores_from_counts(tp, fp, fn)}
    false_by_tile = false_alerts.sum(axis=(1, 2))
    count = max(1, len(false_by_tile) // 10)
    concentration = (int(np.sort(false_by_tile)[-count:].sum()) / int(false.sum())) if false.sum() else 0.0
    return rows, concentration


def main():
    reference = json.loads(BENCHMARK.read_text(encoding="utf-8"))["models"][MODEL]["seeds"]
    _, valid_labels = load_split("val")
    raw_test, test_labels = load_split("test")
    groups = group_pixels(raw_test)
    runs = []
    for prior in reference:
        seed = prior["seed"]
        folder = SOURCE / f"seed_{seed}"
        valid_scores = np.load(folder / "val_scores.npy", mmap_mode="r")
        test_scores = np.load(folder / "test_scores.npy", mmap_mode="r")
        threshold, val_precision, val_recall = threshold_for_precision(valid_scores, valid_labels)
        row = {"seed": seed, "target_validation": {"threshold": threshold, "precision": val_precision,
                                                   "recall": val_recall}, "test": {}}
        for name, value in (("max_validation_f1", prior["val"]["threshold"]), ("target_precision", threshold)):
            test_metrics = compute_metrics(test_scores, test_labels, threshold=value)
            if name == "max_validation_f1" and test_metrics != prior["test"]:
                raise ValueError(f"The test metrics for seed {seed} differ from the benchmark run.")
            regions, concentration = break_down(test_scores, test_labels, groups, value)
            if any(sum(region[key] for region in regions.values()) != test_metrics[key] for key in ("tp", "fp", "fn")):
                raise ValueError("The distance-group counts do not sum to full test counts.")
            row["test"][name] = {"overall": test_metrics, "regions": regions,
                                  "fp_fraction_in_highest_fp_10pct_tiles": concentration}
        runs.append(row)
        print(f"Seed {seed}: test precision {prior['test']['precision']:.3%} -> "
              f"{row['test']['target_precision']['overall']['precision']:.3%}", flush=True)

    report = {"model": MODEL, "test_tiles": len(test_labels), "validation_target_precision": TARGET,
              "seeds": runs, "mean": {}}
    for mode in runs[0]["test"]:
        items = [run["test"][mode] for run in runs]
        report["mean"][mode] = {
            "overall": {key: mean(item["overall"][key] for item in items) for key in items[0]["overall"]},
            "regions": {region: {key: mean(item["regions"][region][key] for item in items)
                                 for key in items[0]["regions"][region]} for region in REGIONS},
            "fp_fraction_in_highest_fp_10pct_tiles": mean(item["fp_fraction_in_highest_fp_10pct_tiles"] for item in items),
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temp = OUT.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(OUT)


if __name__ == "__main__":
    main()
