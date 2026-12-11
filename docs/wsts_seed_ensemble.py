"""Compare an equal-weight seed ensemble with its three frozen members."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.evaluate_spread import top_one_percent

from .wsts_archive import CONFIRM_TEST, EXTRA_TEST, TEST_EVENTS
from .wsts_event_diversity import SEEDS
from .wsts_learning_curve import OUT as CURVE_OUT, score_predictions
from .wsts_learning_curve_test import OUT as TEST_OUT
from .wsts_temporal_pilot import DATA, build_model, describe, load_windows, predict, tensors


OUT = Path("runs/wsts_seed_ensemble")
CONTROL = CURVE_OUT / "events_96"
TEST_CONTROL = TEST_OUT / "optimizer_steps"
MODEL = "events_95_steps_340"


def headline(metrics):
    return {"ap_new": metrics["ap_new"], "event_ap_new": metrics["mean_positive_event_ap_new"],
            "top_1pct_precision": metrics["top_1pct"]["precision"], "top_1pct_hits": metrics["top_1pct"]["hits"],
            "far_top_1pct_hits": metrics["far_top_1pct"]["hits"]}


def compare(data, scores, expected, output_name):
    members = []
    ensemble_scores = np.zeros(data[1].shape, dtype=np.float32)
    for seed, prediction in zip(SEEDS, scores, strict=True):
        if prediction.shape != data[1].shape:
            raise ValueError(f"Seed {seed}: prediction and target shapes differ for {output_name}.")
        result = score_predictions(prediction, data)
        if expected is not None and any(result[key] != expected[seed][key] for key in result):
            raise ValueError(f"Seed {seed}: prediction metrics differ from the saved {output_name} evaluation.")
        members.append({"seed": seed, **headline(result)})
        ensemble_scores += prediction
    ensemble_scores /= len(SEEDS)
    np.save(OUT / f"{output_name}_scores.npy", ensemble_scores)
    ensemble = score_predictions(ensemble_scores, data)
    print(f"{output_name}: ensemble AP-new {ensemble['ap_new']:.5f}", flush=True)
    return {"data": describe(data), "members": members, "member_mean": {
        key: mean(row[key] for row in members) for key in headline(ensemble)
    }, "ensemble": headline(ensemble), "ensemble_metrics": ensemble}


def far_event_breakdown(data, reference, ensemble):
    x, targets, events = data
    event_ids, event_index = np.unique(events, return_inverse=True)
    far_window, far_row, far_column = np.nonzero((targets != -1) & (x[:, 1] < np.float32(1 / 6)))
    index = (far_window, far_row, far_column)
    positives = targets[index] == 1
    event = event_index[far_window]
    tie_order = np.random.default_rng(42).permutation(len(event))

    def counts(scores):
        selected = top_one_percent(scores[index], tie_order)
        return (np.bincount(event[selected], minlength=len(event_ids)),
                np.bincount(event[selected[positives[selected]]], minlength=len(event_ids)))

    reference_alerts, reference_hits = counts(reference)
    ensemble_alerts, ensemble_hits = counts(ensemble)
    positive_counts = np.bincount(event[positives], minlength=len(event_ids))
    return [{"event": name, "positive_pixels": int(total), "reference_alerts": int(ref_alerts),
             "reference_hits": int(ref_hits), "ensemble_alerts": int(ens_alerts), "ensemble_hits": int(ens_hits),
             "delta_hits": int(ens_hits - ref_hits)}
            for name, total, ref_alerts, ref_hits, ens_alerts, ens_hits in zip(
                event_ids, positive_counts, reference_alerts, reference_hits, ensemble_alerts, ensemble_hits, strict=True
            )]


def confirm(control):
    prior = {path.stem for folder in (DATA, EXTRA_TEST) for path in folder.glob("2020_fire_*.npz")}
    new = {path.stem for path in CONFIRM_TEST.glob("2020_fire_*.npz")}
    if prior & new or len(prior) != 2 * TEST_EVENTS or len(new) != TEST_EVENTS:
        raise ValueError("Confirmation requires a complete third sample disjoint from both prior test samples.")
    data = load_windows((2020,), expected_events=TEST_EVENTS, data_dir=CONFIRM_TEST)
    loader = DataLoader(tensors(data[0], data[1], 5), batch_size=8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    scores = []
    for seed in SEEDS:
        model = build_model(False).to(device)
        checkpoint = CONTROL / f"seed_{seed}" / "5_day.pt"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        scores.append(predict(model, loader, device, amp))
    reference_seed = max(control["seeds"], key=lambda row: row["ap_new"])["seed"]
    report = {"train": control["train"], "optimizer_steps": control["optimizer_steps"],
              "weights": [1 / len(SEEDS)] * len(SEEDS), "events_sampled": sorted(new),
              "reference_seed_selected_on_validation": reference_seed,
              "evaluation": compare(data, scores, None, "test_2020_confirmation")}
    ensemble = np.load(OUT / "test_2020_confirmation_scores.npy", mmap_mode="r")
    by_event = far_event_breakdown(data, scores[SEEDS.index(reference_seed)], ensemble)
    reference = next(row for row in report["evaluation"]["members"] if row["seed"] == reference_seed)
    if (sum(row["reference_hits"] for row in by_event), sum(row["ensemble_hits"] for row in by_event)) != (
        reference["far_top_1pct_hits"], report["evaluation"]["ensemble"]["far_top_1pct_hits"],
    ):
        raise ValueError("The event breakdown does not match the global top 1% metric.")
    report["far_top_1pct_by_event"] = by_event
    (OUT / "confirmation_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true", help="Evaluate on the third, disjoint 2020 sample.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    control = json.loads((CONTROL / "summary.json").read_text(encoding="utf-8"))
    if args.confirm:
        confirm(control)
        return
    test_control = json.loads((TEST_CONTROL / "summary.json").read_text(encoding="utf-8"))
    validation = load_windows((2018,), expected_events=12)
    val_scores = [np.load(CONTROL / f"seed_{seed}" / "5_day_scores.npy", mmap_mode="r") for seed in SEEDS]
    summary = {"train": control["train"], "optimizer_steps": control["optimizer_steps"],
               "weights": [1 / len(SEEDS)] * len(SEEDS), "evaluation": {}}
    summary["evaluation"]["validation_2018"] = compare(
        validation, val_scores, {row["seed"]: row for row in control["seeds"]}, "validation_2018",
    )

    original = load_windows((2020,), expected_events=TEST_EVENTS, data_dir=DATA)
    extra = load_windows((2020,), expected_events=TEST_EVENTS, data_dir=EXTRA_TEST)
    if set(original[2]) & set(extra[2]):
        raise ValueError("The two test samples overlap.")
    pooled = tuple(np.concatenate(field) for field in zip(original, extra, strict=True))
    test_scores = [np.load(TEST_CONTROL / f"{MODEL}_seed_{seed}_scores.npy", mmap_mode="r") for seed in SEEDS]
    split = len(original[1])
    cases = (("original", original, [scores[:split] for scores in test_scores]),
             ("extra", extra, [scores[split:] for scores in test_scores]), ("pooled", pooled, test_scores))
    for key, data, predictions in cases:
        expected = {row["seed"]: row[key] for row in test_control["variants"][MODEL]["seeds"]}
        name = f"test_2020_{key}"
        summary["evaluation"][name] = compare(data, predictions, expected, name)

    temp = OUT / "summary.tmp"
    temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temp.replace(OUT / "summary.json")


if __name__ == "__main__":
    main()
