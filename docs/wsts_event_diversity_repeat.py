"""Repeat the fixed-window event-diversity comparison across three window draws."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import DataLoader

from .wsts_archive import EXTRA_TEST, TEST_EVENTS
from .wsts_event_diversity import OUT as DIVERSITY_OUT, SEEDS, diverse_indices, window_counts
from .wsts_learning_curve import OUT as CURVE_OUT, STEPS, score_predictions, training_windows
from .wsts_learning_curve_test import OUT as TEST_OUT
from .wsts_seed_ensemble import far_event_breakdown, headline
from .wsts_temporal_pilot import DATA, build_model, describe, load_windows, predict, tensors, train_variant


OUT = Path("runs/wsts_event_diversity_repeat")
SELECTION_SEEDS = (2027, 2028, 2029)
BASELINE = "events_24_windows_134"


def time_stratified_indices(events, random_indices):
    """Keep each event's allocation and select the midpoint of each rank bin."""
    selected = []
    for event, count in window_counts(events[random_indices]).items():
        in_order = np.flatnonzero(events == event)
        positions = ((2 * np.arange(count) + 1) * len(in_order)) // (2 * count)
        selected.extend(in_order[positions])
    return np.sort(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-stratified", action="store_true",
                        help="Hold event counts fixed and choose windows at evenly spaced ranks.")
    args = parser.parse_args()
    output = OUT / "time_stratified" if args.time_stratified else OUT
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to match the saved control runs.")
    device = torch.device("cuda")
    amp = torch.cuda.is_bf16_supported()
    control = training_windows(24)
    candidates = training_windows(48)
    validation = load_windows((2018,), expected_events=12)
    original = load_windows((2020,), expected_events=TEST_EVENTS, data_dir=DATA)
    extra = load_windows((2020,), expected_events=TEST_EVENTS, data_dir=EXTRA_TEST)
    if set(original[2]) & set(extra[2]):
        raise ValueError("The two 2020 test samples overlap.")
    test = tuple(np.concatenate(fields) for fields in zip(original, extra, strict=True))
    test_loader = DataLoader(tensors(test[0], test[1], 5), batch_size=8)

    val_prior = json.loads((CURVE_OUT / "events_24" / "summary.json").read_text(encoding="utf-8"))
    test_prior = json.loads((TEST_OUT / "summary.json").read_text(encoding="utf-8"))
    first = json.loads((DIVERSITY_OUT / "summary.json").read_text(encoding="utf-8"))
    if (val_prior["train"], val_prior["validation"], val_prior["optimizer_steps"], val_prior["batch_size"],
        test_prior["test"]["pooled"]) != (describe(control), describe(validation), STEPS, 8, describe(test)):
        raise ValueError("The stored baseline does not match the training and evaluation sets.")
    base_val = {row["seed"]: headline(row) for row in val_prior["seeds"]}
    base_test = {row["seed"]: headline(row["pooled"]) for row in test_prior["variants"][BASELINE]["seeds"]}
    base_scores = {seed: np.load(TEST_OUT / f"{BASELINE}_seed_{seed}_scores.npy", mmap_mode="r") for seed in SEEDS}
    for seed, scores in base_scores.items():
        if headline(score_predictions(scores, test)) != base_test[seed]:
            raise ValueError(f"Baseline score file for model seed {seed} does not match the test summary.")

    summary = {"validation": describe(validation), "test_2020": describe(test), "control": describe(control),
               "steps": STEPS, "batch_size": 8, "time_stratified": args.time_stratified, "draws": []}
    seen = {tuple(first["diverse_indices_in_48_event_pool"])}
    for selection_seed in SELECTION_SEEDS:
        indices = diverse_indices(control[2], candidates[2], selection_seed=selection_seed)
        if args.time_stratified:
            indices = time_stratified_indices(candidates[2], indices)
        if tuple(indices) in seen:
            raise ValueError(f"Window selection {selection_seed} duplicates another draw.")
        seen.add(tuple(indices))
        training = tuple(field[indices] for field in candidates)
        draw = {"selection_seed": selection_seed, "train": describe(training), "indices": indices.tolist(),
                "windows_per_event": window_counts(training[2]), "pairs": []}
        for seed in SEEDS:
            folder = output / f"selection_{selection_seed}" / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            checkpoint = folder / "5_day.pt"
            validation_scores = folder / "5_day_scores.npy"
            if not (checkpoint.is_file() and validation_scores.is_file()):
                print(f"Training window selection {selection_seed}, model seed {seed}", flush=True)
                train_variant(5, training, validation, device, seed=seed, out=folder, max_steps=STEPS)
            model = build_model(False).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            scores = predict(model, test_loader, device, amp)
            observed_val = headline(score_predictions(np.load(validation_scores), validation))
            observed_test = headline(score_predictions(scores, test))
            breakdown = far_event_breakdown(test, base_scores[seed], scores)
            if sum(row["delta_hits"] for row in breakdown) != (
                observed_test["far_top_1pct_hits"] - base_test[seed]["far_top_1pct_hits"]
            ):
                raise ValueError("The event breakdown does not sum to the overall difference.")
            draw["pairs"].append({"seed": seed, "validation": {"control": base_val[seed], "diverse": observed_val},
                                  "test_2020": {"control": base_test[seed], "diverse": observed_test},
                                  "far_top_1pct_by_event": breakdown})
            print(f"Selection {selection_seed}, model seed {seed}: test AP-new {observed_test['ap_new']:.5f}; "
                  f"far hits {base_test[seed]['far_top_1pct_hits']} -> {observed_test['far_top_1pct_hits']}", flush=True)

        draw["mean_delta"] = {split: {
            key: mean(pair[split]["diverse"][key] - pair[split]["control"][key] for pair in draw["pairs"])
            for key in base_val[SEEDS[0]]
        } for split in ("validation", "test_2020")}
        summary["draws"].append(draw)
        temp = output / "summary.tmp"
        temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temp.replace(output / "summary.json")


if __name__ == "__main__":
    main()
