"""Test extra BCE weight for the highest-scoring negative training pixels."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .wsts_event_diversity import OUT as DIVERSITY_OUT
from .wsts_learning_curve import STEPS, score_predictions, training_windows
from .wsts_temporal_pilot import describe, load_windows, train_variant


OUT = Path("runs/wsts_hard_negatives")
EXTRA_WEIGHT = 3.0


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to match the saved control runs.")
    device = torch.device("cuda")
    prior = json.loads((DIVERSITY_OUT / "summary.json").read_text(encoding="utf-8"))
    windows = training_windows(48)
    indices = prior["diverse_indices_in_48_event_pool"]
    training = tuple(values[indices] for values in windows)
    validation = load_windows((2018,), expected_events=12)
    if (prior["diverse"], prior["validation"], prior["optimizer_steps"], prior["batch_size"]) != (
        describe(training), describe(validation), STEPS, 8,
    ):
        raise ValueError("The saved BCE control does not match this comparison.")
    summary = {"train": describe(training), "validation": describe(validation), "optimizer_steps": STEPS,
               "batch_size": 8, "high_score_negative_fraction": 0.01, "extra_weight": EXTRA_WEIGHT, "pairs": []}
    for pair in prior["pairs"]:
        seed = pair["seed"]
        control_path = DIVERSITY_OUT / f"seed_{seed}" / "5_day_scores.npy"
        control = score_predictions(np.load(control_path), validation)
        if control != pair["diverse"]:
            raise ValueError(f"Saved BCE control scores for seed {seed} do not match the summary.")
        run = OUT / f"seed_{seed}"
        run.mkdir(parents=True, exist_ok=True)
        score_path = run / "5_day_scores.npy"
        if not (score_path.is_file() and (run / "5_day.pt").is_file()):
            print(f"Extra negative weight, seed {seed}", flush=True)
            train_variant(5, training, validation, device, seed=seed, out=run, max_steps=STEPS,
                          hard_negative_extra=EXTRA_WEIGHT)
        result = score_predictions(np.load(score_path), validation)
        summary["pairs"].append({"seed": seed, "bce": control, "hard_negatives": result})
        print(f"Seed {seed}: top 1% precision {control['top_1pct']['precision']:.3%} -> "
              f"{result['top_1pct']['precision']:.3%}", flush=True)

    summary["mean"] = {}
    for name in ("bce", "hard_negatives"):
        rows = [pair[name] for pair in summary["pairs"]]
        summary["mean"][name] = {
            "ap_new": mean(row["ap_new"] for row in rows),
            "event_ap_new": mean(row["mean_positive_event_ap_new"] for row in rows),
            "top_1pct_precision": mean(row["top_1pct"]["precision"] for row in rows),
            "top_1pct_hits": mean(row["top_1pct"]["hits"] for row in rows),
            "far_top_1pct_hits": mean(row["far_top_1pct"]["hits"] for row in rows),
        }
    temp = OUT / "summary.tmp"
    temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temp.replace(OUT / "summary.json")


if __name__ == "__main__":
    main()
