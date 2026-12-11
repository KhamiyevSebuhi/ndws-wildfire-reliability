"""Measure spread prevalence and model ranking as distance from observed fire grows."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.ndimage import distance_transform_edt

from src.constants import PREV_FIRE_IDX
from src.data import load_split
from src.metrics import average_precision
from .ndws_precision_diagnostics import BENCHMARK, MODEL, SOURCE


OUT = Path("results/ndws_far_diagnostics.json")
BANDS = {"up_to_1px": (0, 1), "1_to_5px": (1, 5), "5_to_10px": (5, 10),
         "over_10px": (10, np.inf), "over_5px": (5, np.inf)}


def observed_distance(raw):
    previous = raw[:, PREV_FIRE_IDX]
    distances = np.full(previous.shape, np.inf, dtype=np.float32)
    for i, tile in enumerate(previous):
        if (tile == 1).any():
            distances[i] = distance_transform_edt(tile != 1)
    return distances


def main():
    run = json.loads(BENCHMARK.read_text(encoding="utf-8"))["models"][MODEL]
    report = {"model": MODEL, "bands": {}}
    for split in ("train", "val", "test"):
        raw, labels = load_split(split)
        distance = observed_distance(raw)
        eligible = (raw[:, PREV_FIRE_IDX] == 0) & (labels != -1) & np.isfinite(distance)
        scores = [] if split == "train" else [
            (row["seed"], np.load(SOURCE / f"seed_{row['seed']}" / f"{split}_scores.npy", mmap_mode="r"),
             row["val"]["threshold"]) for row in run["seeds"]
        ]
        results = {}
        for name, (low, high) in BANDS.items():
            mask = eligible & (distance > low) & (distance <= high)
            positive = labels[mask] == 1
            count = int(positive.sum())
            entry = {"eligible_pixels": len(positive), "new_fire_pixels": count, "positive_rate": count / len(positive)}
            if scores:
                entry["distance_only_ap"] = average_precision(-distance[mask], positive)
                rows = []
                for seed, prediction, threshold in scores:
                    regional = prediction[mask]
                    rows.append({"seed": seed, "ap": average_precision(regional, positive),
                                 "recall_at_global_threshold": float((regional[positive] >= threshold).mean()),
                                 "median_score_on_positive": float(np.median(regional[positive])),
                                 "median_score_on_negative": float(np.median(regional[~positive]))})
                entry["seeds"] = rows
                entry["model_mean"] = {key: mean(row[key] for row in rows) for key in rows[0] if key != "seed"}
            results[name] = entry
        report["bands"][split] = results
    temp = OUT.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(OUT)


if __name__ == "__main__":
    main()
