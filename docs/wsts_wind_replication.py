"""Evaluate the frozen WSTS wind comparison on a second external year."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .wsts_plus_external import SAMPLE_SIZE, fetch
from .wsts_wind_transfer import OUT as SOURCE, SEEDS, STEPS, encode_wind, headline, source_paths, with_alignment


YEAR = 2023
DATA = Path(f"data/raw/wsts_plus_{YEAR}_wind")
OUT = Path(f"runs/wsts_wind_replication_{YEAR}")


def read_wind(raster):
    speed, bearing = raster.read([7, 8], masked=True, out_dtype="float32").filled(np.nan)
    return {"wind": encode_wind(speed, bearing)}


def evaluate():
    import torch
    from torch.utils.data import DataLoader

    from src.models.unet import UNET
    from .wsts_learning_curve import score_predictions
    from .wsts_seed_ensemble import far_event_breakdown
    from .wsts_temporal_pilot import describe, load_windows, predict, tensors

    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    paths = source_paths(DATA, (YEAR,), SAMPLE_SIZE)
    if manifest["year"] != YEAR or {p.stem for p in paths} != {f"{YEAR}_{event}" for event in manifest["sample"]}:
        raise ValueError("The external event files do not match the saved sample.")
    prior = json.loads((SOURCE / "summary.json").read_text(encoding="utf-8"))
    if prior["steps"] != STEPS:
        raise ValueError("The checkpoints do not match the prior wind comparison.")
    data = load_windows((YEAR,), SAMPLE_SIZE, data_dir=DATA, wind_dir=DATA)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    summary = {"manifest": manifest, "test": describe(data), "wind_coverage": float(data[0][:, 8].mean()),
               "steps": STEPS, "models": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("wind", "wind_alignment"):
        if [row["seed"] for row in prior["models"][name]["seeds"]] != list(SEEDS):
            raise ValueError(f"The previous experiment is missing seed results for {name}.")
        inputs, labels, _ = test = with_alignment(data, name == "wind_alignment")
        loader = DataLoader(tensors(inputs, labels, 5), batch_size=8)
        rows = []
        for seed in SEEDS:
            checkpoint = SOURCE / name / f"seed_{seed}" / "5_day.pt"
            model = UNET(in_channels=10, features=(16, 32, 64)).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            scores = predict(model, loader, device, amp)
            np.save(OUT / f"{name}_seed_{seed}_scores.npy", scores)
            metrics = headline(score_predictions(scores, test))
            rows.append({"seed": seed, **metrics})
            print(f"{YEAR} {name}, seed {seed}: AP-new {metrics['ap_new']:.5f}, "
                  f"far hits {metrics['far_top_1pct_hits']}", flush=True)
        summary["models"][name] = {"seeds": rows, "mean": {key: mean(row[key] for row in rows) for key in metrics}}
    summary["far_top_1pct_by_event"] = []
    for baseline, aligned in zip(summary["models"]["wind"]["seeds"],
                                 summary["models"]["wind_alignment"]["seeds"], strict=True):
        seed = baseline["seed"]
        scores = [np.load(OUT / f"{name}_seed_{seed}_scores.npy", mmap_mode="r")
                  for name in ("wind", "wind_alignment")]
        events = far_event_breakdown(data, *scores)
        if sum(row["delta_hits"] for row in events) != aligned["far_top_1pct_hits"] - baseline["far_top_1pct_hits"]:
            raise ValueError(f"Event hit counts do not match the aggregate for seed {seed}.")
        summary["far_top_1pct_by_event"].append({"seed": seed, "events": events})
    temp = OUT / "summary.tmp"
    temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temp.replace(OUT / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fetch", "evaluate"))
    parser.add_argument("--year", type=int, choices=(2017, YEAR), default=YEAR)
    args = parser.parse_args()
    if args.mode == "fetch":
        fetch(year=args.year, data_dir=Path(f"data/raw/wsts_plus_{args.year}_wind"), read_extra=read_wind)
    else:
        if args.year != YEAR:
            parser.error("evaluate is only available for the frozen 2023 test")
        evaluate()
