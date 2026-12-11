"""Compare frozen historical-proximity and control checkpoints on WSTS+ 2016."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.metrics import average_precision
from src.models.unet import UNET
from .wsts_history_proximity import CONTROL, OUT, SEEDS, STEPS, add_proximity, far_mask, past_fire
from .wsts_plus_external import SAMPLE_SIZE
from .wsts_temporal_pilot import describe, load_windows, predict, tensors
from .wsts_wind_transfer import with_alignment


YEAR = 2016
DATA = Path(f"data/raw/wsts_plus_{YEAR}_wind")
RESULTS = OUT / f"test_{YEAR}"


def main():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    paths = {p.stem for p in DATA.glob(f"{YEAR}_fire_*.npz")}
    if manifest["year"] != YEAR or paths != {f"{YEAR}_{event}" for event in manifest["sample"]}:
        raise ValueError("The event files do not match the frozen test sample.")
    prior = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    if prior["steps"] != STEPS or any(
        [row["seed"] for row in prior["models"][name]["seeds"]] != list(SEEDS)
        for name in ("control", "past_proximity")
    ):
        raise ValueError("The prior experiment does not match the checkpoint budget or seeds.")

    data = with_alignment(load_windows((YEAR,), SAMPLE_SIZE, data_dir=DATA, wind_dir=DATA), False)
    _, labels, events = data
    far = far_mask(data)
    primary = far & ~past_fire(data)
    positive = int((labels[primary] == 1).sum())
    if not positive:
        raise ValueError("There are no positives in the primary mask.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    summary = {
        "manifest": manifest, "test": describe(data), "steps": STEPS, "device": str(device), "bf16": amp,
        "primary_metric": "AP-new on valid pixels more than 5 pixels from today's fire, with no same-pixel fire in the preceding four days",
        "primary_pixels": int(primary.sum()), "primary_positives": positive,
        "primary_positive_events": len(set(events[np.any(primary & (labels == 1), axis=(1, 2))])),
        "wind_coverage": float(data[0][:, 8].mean()), "seeds": [],
    }
    loaders = {
        name: DataLoader(tensors(variant[0], labels, 5), batch_size=8)
        for name, variant in (("control", data), ("past_proximity", add_proximity(data)))
    }
    for seed in SEEDS:
        row = {"seed": seed}
        checkpoints = {"control": CONTROL / "5_day" / f"seed_{seed}" / "5_day.pt",
                       "past_proximity": OUT / "past_proximity" / f"seed_{seed}" / "5_day.pt"}
        for name, checkpoint in checkpoints.items():
            model = UNET(in_channels=10, features=(16, 32, 64)).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            scores = predict(model, loaders[name], device, amp)
            if scores.shape != labels.shape or not np.isfinite(scores).all():
                raise ValueError(f"Invalid predictions for {name}, seed {seed}.")
            row[name] = {"primary_ap_new": average_precision(scores[primary], labels[primary] == 1),
                         "all_far_ap_new": average_precision(scores[far], labels[far] == 1)}
        row["primary_delta"] = row["past_proximity"]["primary_ap_new"] - row["control"]["primary_ap_new"]
        summary["seeds"].append(row)
        print(json.dumps(row), flush=True)
    summary["mean"] = {
        name: {metric: mean(row[name][metric] for row in summary["seeds"])
               for metric in ("primary_ap_new", "all_far_ap_new")}
        for name in loaders
    }
    summary["mean_primary_delta"] = mean(row["primary_delta"] for row in summary["seeds"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    temp = RESULTS / "summary.tmp"
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(RESULTS / "summary.json")


if __name__ == "__main__":
    main()
