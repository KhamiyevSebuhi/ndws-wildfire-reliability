"""Tune a distance-dependent blend on 2018 and score the frozen blend on 2020."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .wsts_archive import CONFIRM_TEST, EXTRA_TEST, TEST_EVENTS
from .wsts_learning_curve import score_predictions
from .wsts_seed_ensemble import CONTROL, MODEL, OUT as ENSEMBLE_OUT, TEST_CONTROL, far_event_breakdown, headline
from .wsts_temporal_pilot import DATA, build_model, describe, load_windows, predict, tensors


OUT = Path("runs/wsts_distance_blend")
FAR_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
AP_TOLERANCE = 0.002
FAR_DISTANCE = 5


def scores_for_weight(data, single, ensemble, weight):
    if single.shape != data[1].shape or ensemble.shape != single.shape:
        raise ValueError("The blend requires one score per target pixel from each model.")
    far = data[0][:, 1] < np.float32(1 / (1 + FAR_DISTANCE))
    scores = single.copy()
    scores[far] = (1 - weight) * single[far] + weight * ensemble[far]
    return scores


def evaluate(data, single, ensemble, weight):
    blend = scores_for_weight(data, single, ensemble, weight)
    models = {name: headline(score_predictions(scores, data))
              for name, scores in (("single", single), ("ensemble", ensemble), ("blend", blend))}
    return models, blend


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    control = json.loads((CONTROL / "summary.json").read_text(encoding="utf-8"))
    seed = max(control["seeds"], key=lambda row: row["ap_new"])["seed"]
    validation = load_windows((2018,), expected_events=12)
    val_single = np.load(CONTROL / f"seed_{seed}" / "5_day_scores.npy")
    val_ensemble = np.load(ENSEMBLE_OUT / "validation_2018_scores.npy")
    sweep = [{"weight": weight, **headline(score_predictions(
        scores_for_weight(validation, val_single, val_ensemble, weight), validation,
    ))} for weight in FAR_WEIGHTS]
    baseline_ap = sweep[0]["ap_new"]
    permitted = [row for row in sweep if row["ap_new"] >= baseline_ap - AP_TOLERANCE]
    winner = max(permitted, key=lambda row: (row["far_top_1pct_hits"], row["ap_new"], -row["weight"]))
    weight = winner["weight"]
    print(f"Selected on validation: far ensemble weight {weight:g}", flush=True)
    val_models, _ = evaluate(validation, val_single, val_ensemble, weight)

    original = load_windows((2020,), expected_events=TEST_EVENTS, data_dir=DATA)
    extra = load_windows((2020,), expected_events=TEST_EVENTS, data_dir=EXTRA_TEST)
    confirmation = load_windows((2020,), expected_events=TEST_EVENTS, data_dir=CONFIRM_TEST)
    if len(set(np.concatenate((original[2], extra[2], confirmation[2])))) != sum(
        len(np.unique(data[2])) for data in (original, extra, confirmation)
    ):
        raise ValueError("The evaluation cohorts overlap.")
    pooled = tuple(np.concatenate(fields) for fields in zip(original, extra, strict=True))
    pooled_single = np.load(TEST_CONTROL / f"{MODEL}_seed_{seed}_scores.npy")
    pooled_ensemble = np.load(ENSEMBLE_OUT / "test_2020_pooled_scores.npy")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(False).to(device)
    model.load_state_dict(torch.load(CONTROL / f"seed_{seed}" / "5_day.pt", map_location="cpu", weights_only=True))
    loader = DataLoader(tensors(confirmation[0], confirmation[1], 5), batch_size=8)
    confirmation_single = predict(model, loader, device, device.type == "cuda" and torch.cuda.is_bf16_supported())
    confirmation_ensemble = np.load(ENSEMBLE_OUT / "test_2020_confirmation_scores.npy")

    summary = {"reference_seed": seed, "far_distance_px": FAR_DISTANCE, "ap_tolerance": AP_TOLERANCE,
               "selected_weight": weight, "validation_sweep": sweep, "evaluation": {
                   "validation_2018": {"data": describe(validation), "models": val_models},
               }}
    for name, data, single, ensemble in (
        ("test_2020_pooled", pooled, pooled_single, pooled_ensemble),
        ("test_2020_confirmation", confirmation, confirmation_single, confirmation_ensemble),
    ):
        models, blend = evaluate(data, single, ensemble, weight)
        entry = {"data": describe(data), "models": models}
        if weight == 0.0:
            fixed = scores_for_weight(data, single, ensemble, 1.0)
            entry["exploratory_full_far_replacement"] = headline(score_predictions(fixed, data))
        if name == "test_2020_confirmation":
            previous = json.loads((ENSEMBLE_OUT / "confirmation_summary.json").read_text(encoding="utf-8"))
            previous_single = next(row for row in previous["evaluation"]["members"] if row["seed"] == seed)
            if (models["single"] != {key: previous_single[key] for key in models["single"]}
                    or models["ensemble"] != previous["evaluation"]["ensemble"]):
                raise ValueError("Confirmation scores do not match the prior evaluation.")
            entry["far_top_1pct_by_event"] = far_event_breakdown(data, single, blend)
        summary["evaluation"][name] = entry
        np.save(OUT / f"{name}_scores.npy", blend)
        print(f"{name}: single AP-new {models['single']['ap_new']:.5f}, "
              f"blend {models['blend']['ap_new']:.5f}", flush=True)

    temp = OUT / "summary.tmp"
    temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temp.replace(OUT / "summary.json")


if __name__ == "__main__":
    main()
