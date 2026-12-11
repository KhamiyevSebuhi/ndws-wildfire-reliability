"""Evaluate frozen learning-curve and event-diversity checkpoints on 2020 events."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import DataLoader

from .wsts_archive import EXTRA_TEST, TEST_EVENTS
from .wsts_event_diversity import OUT as DIVERSITY_OUT, SEEDS
from .wsts_learning_curve import OUT as CURVE_OUT, score_predictions
from .wsts_temporal_pilot import DATA, build_model, describe, load_windows, predict, tensors


OUT = Path("runs/wsts_learning_curve_test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--longer-training", action="store_true",
                        help="Compare 340 and 680 optimizer steps for the 47- and 95-event sets.")
    args = parser.parse_args()
    original = {path.name for path in DATA.glob("2020_fire_*.npz")}
    extra = {path.name for path in EXTRA_TEST.glob("2020_fire_*.npz")}
    if original & extra or len(original) != TEST_EVENTS or len(extra) != TEST_EVENTS:
        raise ValueError("Expected two disjoint 2020 test samples of the configured size.")

    cohorts = {name: load_windows((2020,), expected_events=TEST_EVENTS, data_dir=folder)
               for name, folder in (("original", DATA), ("extra", EXTRA_TEST))}
    pooled = tuple(np.concatenate(field) for field in zip(*cohorts.values()))
    loader = DataLoader(tensors(pooled[0], pooled[1], 5), batch_size=8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    variants = {"events_24_windows_134": CURVE_OUT / "events_24", "events_47_windows_134": DIVERSITY_OUT,
                "events_47_windows_285": CURVE_OUT / "events_48"}
    sets = {**cohorts, "pooled": pooled}
    split = len(cohorts["original"][1])
    summary = {"year": 2020, "test": {name: describe(data) for name, data in sets.items()}, "variants": {}}
    output = OUT
    if args.longer_training:
        output = OUT / "optimizer_steps"
        previous = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        if previous["test"] != summary["test"]:
            raise ValueError("The 2020 cohorts must match the saved evaluation.")
        summary["variants"]["events_47_steps_340"] = previous["variants"]["events_47_windows_285"]
        variants = {"events_47_steps_680": CURVE_OUT / "events_48_steps_680",
                    "events_95_steps_340": CURVE_OUT / "events_96",
                    "events_95_steps_680": CURVE_OUT / "events_96_steps_680"}
    output.mkdir(parents=True, exist_ok=True)
    for name, source in variants.items():
        rows = []
        for seed in SEEDS:
            model = build_model(False).to(device)
            checkpoint = source / f"seed_{seed}" / "5_day.pt"
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            scores = predict(model, loader, device, amp)
            np.save(output / f"{name}_seed_{seed}_scores.npy", scores)
            predictions = {"original": scores[:split], "extra": scores[split:], "pooled": scores}
            row = {"seed": seed, **{key: score_predictions(predictions[key], data) for key, data in sets.items()}}
            rows.append(row)
            print(f"{name}, seed {seed}: pooled AP-new {row['pooled']['ap_new']:.5f}", flush=True)
        summary["variants"][name] = {"seeds": rows, "mean": {
            key: {
                "ap_new": mean(row[key]["ap_new"] for row in rows),
                "event_ap_new": mean(row[key]["mean_positive_event_ap_new"] for row in rows),
                "top_1pct_precision": mean(row[key]["top_1pct"]["precision"] for row in rows),
                "far_top_1pct_hits": mean(row[key]["far_top_1pct"]["hits"] for row in rows),
            } for key in sets
        }}
    temp = output / "summary.tmp"
    temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temp.replace(output / "summary.json")


if __name__ == "__main__":
    main()
