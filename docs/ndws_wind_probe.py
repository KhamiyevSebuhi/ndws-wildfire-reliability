"""Probe frozen NDWS wind-alignment models by zeroing or reversing the derived channel."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

from src.constants import N_CHANNELS, PREV_FIRE_IDX
from src.data import load_split
from src.evaluate_spread import top_one_percent
from src.metrics import average_precision
from .ndws_factor_attention import SEEDS, evaluate
from .ndws_terrain_features import OUT as TERRAIN_OUT, SOURCE, TerrainUNet, loader
from .wsts_temporal_pilot import predict


OUT = Path("runs/ndws_wind_probe")
MODEL = "slope_wind"
CONTROL = TERRAIN_OUT / "alignment"
MODES = {"zero_alignment": 0, "reverse_alignment": -1}


def modify_alignment(batches, multiplier):
    for x, *_ in batches:
        # Extra channels are raw elevation, signed wind alignment, and signed rise.
        x[:, N_CHANNELS + 1].mul_(multiplier)
        yield x, None


def distance_regions(raw, labels):
    previous = raw[:, PREV_FIRE_IDX]
    eligible = (previous == 0) & (labels != -1)
    distance = np.empty(previous.shape, dtype=np.float32)
    for i, tile in enumerate(previous):
        active = tile == 1
        distance[i] = distance_transform_edt(~active) if active.any() else np.inf
    regions = {"up_to_5px": eligible & (distance <= 5),
               "5_to_10px": eligible & (distance > 5) & (distance <= 10),
               "over_10px": eligible & (distance > 10) & np.isfinite(distance)}
    return eligible, eligible & (distance > 5), regions


def regional_scores(scores, labels, region, order):
    positive = labels[region] == 1
    selected = top_one_percent(scores[region], order)
    return {"ap_new": float(average_precision(scores[region], positive)),
            "top_1pct_hits": int(positive[selected].sum())}


def measure(split, device, amp, reference):
    raw, labels = load_split(split)
    eligible, far, regions = distance_regions(raw, labels)
    orders = {name: np.random.default_rng(42).permutation(int(mask.sum())) for name, mask in regions.items()}
    batches = loader(split, directional=True)
    rows = []
    for seed in SEEDS:
        source = torch.load(SOURCE / f"seed_{seed}" / "model.pt", map_location="cpu", weights_only=True)
        model = TerrainUNet(MODEL, source).to(device)
        folder = CONTROL / MODEL / f"seed_{seed}"
        model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
        original = np.load(folder / f"{split}_scores.npy", mmap_mode="r")
        overall = evaluate(original, labels, eligible, far)
        expected = next(row for row in reference["seeds"] if row["seed"] == seed)
        if any(overall[key] != expected[key] for key in overall):
            raise ValueError(f"Stored {split} scores for seed {seed} do not match the reference summary.")
        base_region = {name: regional_scores(original, labels, mask, orders[name]) for name, mask in regions.items()}
        scenarios = {}
        for name, multiplier in MODES.items():
            scores = predict(model, modify_alignment(batches, multiplier), device, amp)
            current = evaluate(scores, labels, eligible, far)
            delta = {key: current[key] - overall[key] for key in current}
            region_delta = {}
            for region, mask in regions.items():
                changed = regional_scores(scores, labels, mask, orders[region])
                region_delta[region] = {key: changed[key] - base_region[region][key] for key in changed}
            scenarios[name] = {"metrics": current, "delta": delta, "region_delta": region_delta}
            print(f"{split} {seed} {name}: AP-new {delta['ap_new']:+.5f}, "
                  f"far hits {delta['far_top_1pct_hits']:+d}", flush=True)
        rows.append({"seed": seed, "baseline": overall, "baseline_regions": base_region, "scenarios": scenarios})

    report = {"tiles": len(labels), "seeds": rows, "mean": {}}
    for name in MODES:
        scenario = [row["scenarios"][name] for row in rows]
        report["mean"][name] = {
            "delta": {key: mean(row["delta"][key] for row in scenario) for key in overall},
            "region_delta": {region: {key: mean(row["region_delta"][region][key] for row in scenario)
                                      for key in base_region[region]} for region in regions},
        }
    return report


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to match the frozen evaluation.")
    device = torch.device("cuda")
    amp = torch.cuda.is_bf16_supported()
    reference = json.loads((CONTROL / "summary.json").read_text(encoding="utf-8"))
    if reference["alignment_candidate_selected_on_validation"] != MODEL:
        raise ValueError("The saved test evaluation does not describe the wind-alignment model.")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"model": MODEL, "interventions": MODES}
    for split, key in (("val", "validation"), ("test", "test")):
        summary[key] = measure(split, device, amp, reference[key]["models"][MODEL])
        temp = OUT / "summary.tmp"
        temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temp.replace(OUT / "summary.json")


if __name__ == "__main__":
    main()
