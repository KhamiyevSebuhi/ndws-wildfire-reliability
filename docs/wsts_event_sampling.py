"""Compare uniform window sampling with uniform event sampling."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .wsts_learning_curve import STEPS, score_predictions, training_windows
from .wsts_temporal_pilot import describe, load_windows, train_variant


OUT = Path("runs/wsts_event_sampling")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires CUDA.")
    device = torch.device("cuda")
    training = training_windows(48)
    validation = load_windows((2018,), expected_events=12)
    _, window_event, window_counts = np.unique(training[2], return_inverse=True, return_counts=True)
    weights_by_scheme = {"uniform_window": np.ones(len(window_event)),
                         "uniform_event": 1.0 / window_counts[window_event]}
    val_targets, val_events = validation[1:]
    positive_counts = {event: int((val_targets[val_events == event] == 1).sum())
                       for event in np.unique(val_events)}
    small_events = sorted((event for event in positive_counts if positive_counts[event] > 0),
                          key=lambda event: (positive_counts[event], event))
    small_events = small_events[:len(small_events) // 2]
    summary = {
        "train": describe(training), "validation": describe(validation), "optimizer_steps": STEPS,
        "batch_size": 8, "replacement": True, "validation_positive_pixels_per_event": positive_counts,
        "fewer_positive_pixels_events": small_events, "schemes": {},
    }
    print(f"Training set: {summary['train']}; smaller validation events: {len(small_events)}", flush=True)
    for name, weights in weights_by_scheme.items():
        event_probabilities = np.bincount(window_event, weights=weights) / weights.sum()
        scheme = {"min_event_probability": float(event_probabilities.min()),
                  "max_event_probability": float(event_probabilities.max()), "seeds": []}
        summary["schemes"][name] = scheme
        for seed in (42, 43, 44):
            run = OUT / name / f"seed_{seed}"
            run.mkdir(parents=True, exist_ok=True)
            score_path = run / "5_day_scores.npy"
            if not (score_path.is_file() and (run / "5_day.pt").is_file()):
                print(f"{name}, seed {seed}", flush=True)
                train_variant(5, training, validation, device, seed=seed, out=run, max_steps=STEPS,
                              sampling_weights=weights)
            result = score_predictions(np.load(score_path), validation)
            result["fewer_positive_pixels_mean_ap_new"] = mean(
                result["per_event_ap_new"][event] for event in small_events
            )
            scheme["seeds"].append({"seed": seed, **result})
            print(f"{name}, seed {seed}: AP-new {result['ap_new']:.5f}", flush=True)
        rows = scheme["seeds"]
        scheme["mean"] = {
            "ap_new": mean(row["ap_new"] for row in rows),
            "event_ap_new": mean(row["mean_positive_event_ap_new"] for row in rows),
            "fewer_positive_pixels_mean_ap_new": mean(row["fewer_positive_pixels_mean_ap_new"] for row in rows),
            "top_1pct_precision": mean(row["top_1pct"]["precision"] for row in rows),
            "far_top_1pct_hits": mean(row["far_top_1pct"]["hits"] for row in rows),
        }
        temp = OUT / "summary.tmp"
        temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temp.replace(OUT / "summary.json")


if __name__ == "__main__":
    main()
