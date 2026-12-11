"""Evaluate the frozen WSTS and NDWS models under the project's benchmark rules."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.constants import PREV_FIRE_IDX
from src.data import NDWSDataset, fire_distances, load_split
from src.evaluate_spread import top_one_percent
from src.metrics import average_precision, best_f1_threshold, compute_metrics
from src.models.unet import UNET
from .wsts_far_ranking import CONTROL, MODEL, SEEDS, STEPS, load_experiment_windows
from .wsts_history_far import DATA_2022, DATA_2023, SAMPLE_SIZE, far_mask, save
from .wsts_history_proximity import past_fire
from .wsts_history_proximity_holdout import DATA as DATA_2016
from .wsts_land_cover_confirmation import DATA as NEW_2023, verify_sample
from .wsts_temporal_pilot import describe, predict, tensors
from .wsts_wind_transfer import WIND


OUT = Path("results/final_model_benchmark")
NDWS_BENCHMARK = Path("results/huot_model_comparison/metrics.json")
NDWS_TEAM_MODEL = "cross_attention_slope_wind_1360"
NDWS_TEAM_RUN = Path("runs/ndws_terrain_features/alignment/slope_wind")
NDWS_DEMO_WEIGHTS = Path("runs/unet_focal_distance_aux_count/selected_by_ap_new/best.pt")


def rank_metrics(scores, labels, region, order):
    labels = labels[region] == 1
    scores = scores[region]
    top = top_one_percent(scores, order)
    hits = int(labels[top].sum())
    return {"ap": average_precision(scores, labels), "top_1pct_hits": hits,
            "top_1pct_precision": hits / len(top), "top_1pct_recall": hits / int(labels.sum())}


def wsts(device):
    manifest, _ = verify_sample()
    cases = {"2016": (DATA_2016, DATA_2016, SAMPLE_SIZE, 2016),
             "2022": (DATA_2022, WIND, SAMPLE_SIZE, 2022),
             "2023_original": (DATA_2023, DATA_2023, SAMPLE_SIZE, 2023),
             "2023_remaining": (NEW_2023, NEW_2023, len(manifest["sample"]), 2023)}
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    models = {}
    for seed in SEEDS:
        model = MODEL().to(device)
        checkpoint = CONTROL / "5_day" / f"seed_{seed}" / "5_day.pt"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        models[seed] = model
    report = {"training": {"events": 95, "windows": 566, "steps": STEPS}, "splits": {}}
    for name, (folder, wind, count, year) in cases.items():
        data = load_experiment_windows((year,), count, data_dir=folder, wind_dir=wind)
        x, y, _ = data
        masks = {"new": y != -1, "primary": far_mask(data) & ~past_fire(data)}
        orders = {key: np.random.default_rng(42).permutation(int(mask.sum())) for key, mask in masks.items()}
        loader = DataLoader(tensors(x, y, 5), batch_size=8)
        seed_rows = []
        for seed, model in models.items():
            scores = predict(model, loader, device, amp)
            seed_rows.append({"seed": seed, **{key: rank_metrics(scores, y, mask, orders[key])
                                               for key, mask in masks.items()}})
        distance_reference = rank_metrics(x[:, 1], y, masks["primary"], orders["primary"])
        report["splits"][name] = {
            "data": describe(data), "primary_pixels": int(masks["primary"].sum()),
            "primary_positive": int((y[masks["primary"]] == 1).sum()), "seeds": seed_rows,
            "mean": {key: {metric: mean(row[key][metric] for row in seed_rows) for metric in seed_rows[0][key]}
                     for key in masks}, "primary_nearest_fire_baseline": distance_reference,
        }
        print(f"WSTS {name}: primary AP {report['splits'][name]['mean']['primary']['ap']:.6f}", flush=True)
    return report


def ndws(device):
    val_x, val_y = load_split("val")
    test_x, test_y = load_split("test")
    val_new = val_x[:, PREV_FIRE_IDX] == 0
    test_new = test_x[:, PREV_FIRE_IDX] == 0
    distance = fire_distances(test_x[:, PREV_FIRE_IDX])
    far = test_new & np.isfinite(distance) & (distance > 5) & (test_y != -1)
    far_order = np.random.default_rng(42).permutation(int(far.sum()))

    def measure(val_scores, test_scores):
        threshold, _ = best_f1_threshold(val_scores, val_y)
        new_threshold, _ = best_f1_threshold(val_scores, val_y, valid=val_new)
        return {"all": compute_metrics(test_scores, test_y, threshold=threshold),
                "new": compute_metrics(test_scores, test_y, valid=test_new, threshold=new_threshold),
                "far_new": rank_metrics(test_scores, test_y, far, far_order)}

    reference = json.loads(NDWS_BENCHMARK.read_text(encoding="utf-8"))["models"][NDWS_TEAM_MODEL]["seeds"]
    rows = []
    for row in reference:
        seed = row["seed"]
        run = NDWS_TEAM_RUN / f"seed_{seed}"
        val_scores, test_scores = (np.load(run / f"{split}_scores.npy", mmap_mode="r") for split in ("val", "test"))
        scores = measure(val_scores, test_scores)
        if scores["all"] != row["test"]:
            raise ValueError(f"Team benchmark differs from the stored result for seed {seed}.")
        rows.append({"seed": seed, **scores})

    demo = UNET(in_channels=13, auxiliary_count=True).to(device)
    demo.load_state_dict(torch.load(NDWS_DEMO_WEIGHTS, map_location="cpu", weights_only=True))

    def demo_scores(split):
        loader = DataLoader(NDWSDataset(split, fire_feature_mode="distance"), batch_size=16)
        return predict(demo, ((x, y) for x, y, _ in loader), device, False)

    val_scores, test_scores = demo_scores("val"), demo_scores("test")
    return {"test_tiles": len(test_y), "threshold_rule": "max F1 on validation, reused on test",
            "team_model": NDWS_TEAM_MODEL, "team_seeds": rows,
            "team_mean": {region: {metric: mean(row[region][metric] for row in rows)
                                  for metric in ("auc_pr", "precision", "recall", "f1", "iou")}
                          for region in ("all", "new")},
            "team_far_new": {key: mean(row["far_new"][key] for row in rows) for key in rows[0]["far_new"]},
            "demo_model": str(NDWS_DEMO_WEIGHTS), "demo": measure(val_scores, test_scores)}


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"wsts": wsts(device), "ndws": ndws(device)}
    save(summary, OUT)
