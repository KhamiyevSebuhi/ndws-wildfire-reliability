"""Compare event diversity at the same number of training windows."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .wsts_learning_curve import OUT as CURVE_OUT, STEPS, score_predictions, training_windows
from .wsts_temporal_pilot import describe, load_windows, train_variant


OUT = Path("runs/wsts_event_diversity")
SEEDS = (42, 43, 44)
SELECTION_SEED = 2026


def diverse_indices(control_events, candidate_events, *, selection_seed=SELECTION_SEED):
    """Match the control's window count per year and spread it across events."""
    rng = np.random.default_rng(selection_seed)
    selected = []
    for year in ("2019", "2021"):
        budget = int(np.char.startswith(control_events, year).sum())
        event_ids = np.unique(candidate_events[np.char.startswith(candidate_events, year)])
        groups = [rng.permutation(np.flatnonzero(candidate_events == event)) for event in event_ids]
        if not len(event_ids) <= budget <= sum(map(len, groups)):
            raise ValueError(f"Cannot cover all {year} events with {budget} windows.")
        year_indices = []
        for depth in range(max(map(len, groups))):
            available = [group[depth] for group in groups if len(group) > depth]
            year_indices.extend(rng.permutation(available)[:budget - len(year_indices)])
            if len(year_indices) == budget:
                break
        selected.extend(year_indices)
    return np.sort(selected)


def window_counts(events):
    names, counts = np.unique(events, return_counts=True)
    return dict(zip(names.tolist(), counts.tolist()))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to match the saved control runs.")
    device = torch.device("cuda")
    control = training_windows(24)
    candidates = training_windows(48)
    indices = diverse_indices(control[2], candidates[2])
    diverse = tuple(values[indices] for values in candidates)
    validation = load_windows((2018,), expected_events=12)
    control_dir = CURVE_OUT / "events_24"
    previous = json.loads((control_dir / "summary.json").read_text(encoding="utf-8"))
    if (previous["train"], previous["validation"], previous["optimizer_steps"], previous["batch_size"]) != (
        describe(control), describe(validation), STEPS, 8,
    ):
        raise ValueError("The saved control does not match this comparison.")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "optimizer_steps": STEPS, "batch_size": 8, "validation": describe(validation),
        "selection_seed": SELECTION_SEED, "control": describe(control), "diverse": describe(diverse),
        "control_windows_per_event": window_counts(control[2]),
        "diverse_windows_per_event": window_counts(diverse[2]),
        "diverse_indices_in_48_event_pool": indices.tolist(), "pairs": [],
    }
    print(f"Control: {summary['control']} | Diverse: {summary['diverse']}", flush=True)
    for seed in SEEDS:
        baseline = score_predictions(np.load(control_dir / f"seed_{seed}" / "5_day_scores.npy"), validation)
        saved = next(row for row in previous["seeds"] if row["seed"] == seed)
        if any(baseline[key] != saved[key] for key in baseline):
            raise ValueError(f"Saved control scores for seed {seed} do not match the validation summary.")
        run = OUT / f"seed_{seed}"
        run.mkdir(exist_ok=True)
        score_path = run / "5_day_scores.npy"
        if not (score_path.is_file() and (run / "5_day.pt").is_file()):
            print(f"Training diverse window set, seed {seed}", flush=True)
            train_variant(5, diverse, validation, device, seed=seed, out=run, max_steps=STEPS)
        result = score_predictions(np.load(score_path), validation)
        summary["pairs"].append({"seed": seed, "control": baseline, "diverse": result})
        print(f"Seed {seed}: AP-new {baseline['ap_new']:.5f} -> {result['ap_new']:.5f}", flush=True)

    summary["mean"] = {}
    for name in ("control", "diverse"):
        runs = [pair[name] for pair in summary["pairs"]]
        summary["mean"][name] = {
            "ap_new": mean(row["ap_new"] for row in runs),
            "event_ap_new": mean(row["mean_positive_event_ap_new"] for row in runs),
            "top_1pct_precision": mean(row["top_1pct"]["precision"] for row in runs),
            "far_top_1pct_hits": mean(row["far_top_1pct"]["hits"] for row in runs),
        }
    temporary = OUT / "summary.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(OUT / "summary.json")


if __name__ == "__main__":
    main()
