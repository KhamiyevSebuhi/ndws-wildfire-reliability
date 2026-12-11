"""Compare nested WildfireSpreadTS training sets with a fixed optimizer budget."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .wsts_archive import CURVE_48, CURVE_96
from .wsts_temporal_pilot import DATA, describe, far_budget_metrics, load_windows, metrics, train_variant
from src.evaluate_spread import top_one_percent


OUT = Path("runs/wsts_learning_curve")
STEPS = 340
PARTS = ((DATA, 24), (CURVE_48, 24), (CURVE_96, 48))


def training_windows(size):
    parts = PARTS[:(24, 48, 96).index(size) + 1]
    event_ids = set()
    windows = []
    for folder, expected in parts:
        names = {path.stem for year in (2019, 2021) for path in folder.glob(f"{year}_fire_*.npz")}
        if len(names) != expected or names & event_ids:
            raise ValueError(f"{folder} must contain {expected} unique training events.")
        event_ids.update(names)
        windows.append(load_windows((2019, 2021), expected, data_dir=folder))
    return tuple(np.concatenate(fields) for fields in zip(*windows))


def score_predictions(scores, validation):
    x, targets, events = validation
    result = metrics(scores, targets, events)
    eligible = targets != -1
    labels = targets[eligible] == 1
    picks = top_one_percent(scores[eligible], np.random.default_rng(42).permutation(len(labels)))
    hits = int(labels[picks].sum())
    result["top_1pct"] = {"budget": len(picks), "hits": hits, "precision": hits / len(picks),
                          "recall": hits / int(labels.sum())}
    result["far_top_1pct"] = far_budget_metrics(scores, x, targets)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=int, choices=(24, 48, 96))
    parser.add_argument("--steps", type=int, default=STEPS, help="Optimizer steps per seed.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training = training_windows(args.events)
    validation = load_windows((2018,), expected_events=12)
    name = f"events_{args.events}"
    if args.steps != STEPS:
        name += f"_steps_{args.steps}"
    output = OUT / name
    output.mkdir(parents=True, exist_ok=True)
    summary = {"events_sampled": args.events, "optimizer_steps": args.steps, "batch_size": 8,
               "device": str(device), "train": describe(training), "validation": describe(validation), "seeds": []}
    print(json.dumps(summary), flush=True)
    for seed in (42, 43, 44):
        run = output / f"seed_{seed}"
        run.mkdir(exist_ok=True)
        score_path = run / "5_day_scores.npy"
        if not (score_path.is_file() and (run / "5_day.pt").is_file()):
            print(f"Training size {args.events}, seed {seed}", flush=True)
            train_variant(5, training, validation, device, seed=seed, out=run, max_steps=args.steps)
        result = score_predictions(np.load(score_path), validation)
        summary["seeds"].append({"seed": seed, **result})
        print(f"{args.events} events, seed {seed}: AP-new {result['ap_new']:.5f}, "
              f"top 1% precision {result['top_1pct']['precision']:.3%}", flush=True)
        runs = summary["seeds"]
        summary["mean"] = {"ap_new": mean(row["ap_new"] for row in runs),
                           "event_ap_new": mean(row["mean_positive_event_ap_new"] for row in runs),
                           "top_1pct_precision": mean(row["top_1pct"]["precision"] for row in runs),
                           "far_top_1pct_hits": mean(row["far_top_1pct"]["hits"] for row in runs)}
        temp = output / "summary.tmp"
        temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temp.replace(output / "summary.json")


if __name__ == "__main__":
    main()
