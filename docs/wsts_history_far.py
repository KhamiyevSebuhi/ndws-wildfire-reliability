"""Compare one and five days of fire history for distant spread on WSTS+ years."""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.metrics import _pr_curve, compute_metrics
from src.models.unet import UNET
from .wsts_learning_curve import OUT as CURVE_OUT, STEPS, score_predictions, training_windows
from .wsts_plus_external import DATA as DATA_2022, SAMPLE_SIZE
from .wsts_temporal_pilot import build_model, describe, load_windows, predict, tensors, train_variant
from .wsts_wind_replication import DATA as DATA_2023
from .wsts_wind_transfer import EXPANSION_SET, OUT as WIND_OUT, SOURCE_SETS, WIND, with_alignment


OUT = Path("runs/wsts_history_far")
CONTROL = CURVE_OUT / "events_48"
SEEDS = (42, 43, 44)
PRECISION_TARGET = 0.10
REPLACEMENT_SEED = 2026


def far_mask(data):
    x, y, _ = data
    return (y != -1) & (x[:, 1] < np.float32(1 / 6))


def target_point(scores, targets, far):
    precision, recall, thresholds = _pr_curve(scores[far].astype(np.float64), targets[far] == 1)
    eligible = np.flatnonzero((precision >= PRECISION_TARGET) & (recall > 0))
    if not len(eligible):
        return {"threshold": 1.01, "precision": 0.0, "recall": 0.0}
    best = eligible[recall[eligible] == recall[eligible].max()]
    index = best[np.argmax(precision[best])]
    return {"threshold": float(thresholds[index]), "precision": float(precision[index]), "recall": float(recall[index])}


def report_scores(scores, data, far, threshold):
    _, labels, _ = data
    full = score_predictions(scores, data)
    far_metrics = compute_metrics(scores, labels, valid=far, threshold=threshold)
    far_top = full["far_top_1pct"]
    return {"ap_new": full["ap_new"], "event_ap_new": full["mean_positive_event_ap_new"],
            "far_ap_new": far_metrics["auc_pr"], "far_top_1pct_hits": far_top["hits"],
            "far_top_1pct_precision": far_top["precision"],
            "far_top_1pct_recall": far_top["hits"] / int(((labels == 1) & far).sum()),
            "far_precision_at_validation_threshold": far_metrics["precision"],
            "far_recall_at_validation_threshold": far_metrics["recall"],
            "far_curve_at_target": target_point(scores, labels, far)}


def save(summary, output):
    temp = output / "summary.tmp"
    temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temp.replace(output / "summary.json")


def replacement_indices(events, count):
    """Remove windows in proportion to the old years while retaining every event."""
    rng = np.random.default_rng(REPLACEMENT_SEED)
    first_year = np.char.startswith(events, "2019")
    second_year = np.char.startswith(events, "2021")
    if not (first_year | second_year).all():
        raise ValueError("Window replacement expects the original 2019 and 2021 training years.")
    first_count = round(count * first_year.sum() / len(events))
    removed = []
    for mask, quota in ((first_year, first_count), (second_year, count - first_count)):
        index = rng.permutation(np.flatnonzero(mask))
        _, protected = np.unique(events[index], return_index=True)
        available = np.delete(index, protected)
        if len(available) < quota:
            raise ValueError("Not enough windows to replace while keeping every old event.")
        removed.extend(available[:quota])
    return np.sort(removed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wind", action="store_true", help="Give both variants the same archived wind vector.")
    parser.add_argument("--expanded", action="store_true", help="Include 48 additional training events in both wind variants.")
    parser.add_argument("--extra-year", type=int, choices=(2017,), help="Append a separately sampled WSTS+ training year.")
    parser.add_argument("--replace-extra", action="store_true", help="Keep the original window count when adding the extra year.")
    parser.add_argument("--steps", type=int, default=STEPS, help="Optimizer steps per seed.")
    parser.add_argument("--days", type=int, nargs="+", choices=(1, 5), default=(1, 5))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.expanded and not args.wind:
        parser.error("--expanded requires --wind")
    if args.extra_year and not args.expanded:
        parser.error("--extra-year requires --wind and --expanded")
    if args.replace_extra and not args.extra_year:
        parser.error("--replace-extra requires --extra-year")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to match the saved five-day models.")
    device = torch.device("cuda")
    amp = torch.cuda.is_bf16_supported()
    output = OUT / "wind_vector" if args.wind else OUT
    if args.expanded:
        output /= "expanded"
    if args.extra_year:
        output /= f"{'replace' if args.replace_extra else 'plus'}_{args.extra_year}"
    if args.steps != STEPS:
        output /= f"steps_{args.steps}"
    if args.wind:
        sources = (*SOURCE_SETS, EXPANSION_SET) if args.expanded else SOURCE_SETS
        windows = [load_windows(years, count, data_dir=folder, wind_dir=WIND)
                   for folder, years, count in sources]
        train = with_alignment(tuple(np.concatenate(fields) for fields in zip(*windows, strict=True)), False)
        validation = with_alignment(load_windows((2018,), 12, wind_dir=WIND), False)
        tests = {"2022": with_alignment(load_windows((2022,), SAMPLE_SIZE, data_dir=DATA_2022, wind_dir=WIND), False),
                 "2023": with_alignment(load_windows((2023,), SAMPLE_SIZE, data_dir=DATA_2023, wind_dir=DATA_2023), False)}
        prior = json.loads((WIND_OUT / "summary.json").read_text(encoding="utf-8"))
        previous = {row["seed"]: row["validation"]["ap_new"] for row in prior["models"]["wind"]["seeds"]}
        control = WIND_OUT / "wind"
        model_factory = partial(UNET, in_channels=10, features=(16, 32, 64))
        previous_steps = prior["steps"]
    else:
        train = training_windows(48)
        validation = load_windows((2018,), expected_events=12)
        tests = {"2022": load_windows((2022,), SAMPLE_SIZE, data_dir=DATA_2022),
                 "2023": load_windows((2023,), SAMPLE_SIZE, data_dir=DATA_2023)}
        prior = json.loads((CONTROL / "summary.json").read_text(encoding="utf-8"))
        previous = {row["seed"]: row["ap_new"] for row in prior["seeds"]}
        control = CONTROL
        model_factory = partial(build_model, False)
        previous_steps = prior["optimizer_steps"]
    expected_train = prior["train"]
    if args.expanded:
        larger = json.loads((CURVE_OUT / "events_96" / "summary.json").read_text(encoding="utf-8"))
        expected_train = larger["train"]
    if (expected_train, prior["validation"], previous_steps) != (describe(train), describe(validation), STEPS):
        raise ValueError("The five-day model must use the same windows and training budget.")
    extra_manifest = None
    replacement = None
    if args.extra_year:
        extra_dir = Path(f"data/raw/wsts_plus_{args.extra_year}_wind")
        extra_manifest = json.loads((extra_dir / "manifest.json").read_text(encoding="utf-8"))
        event_files = {path.stem for path in extra_dir.glob(f"{args.extra_year}_fire_*.npz")}
        if (extra_manifest["year"] != args.extra_year or len(extra_manifest["sample"]) != SAMPLE_SIZE
                or event_files != {f"{args.extra_year}_{event}" for event in extra_manifest["sample"]}):
            raise ValueError("The additional training files do not match the saved WSTS+ sample.")
        extra = with_alignment(load_windows((args.extra_year,), SAMPLE_SIZE, data_dir=extra_dir, wind_dir=extra_dir), False)
        if args.replace_extra:
            old_events = train[2]
            removed = replacement_indices(old_events, len(extra[1]))
            keep = np.ones(len(old_events), dtype=bool)
            keep[removed] = False
            if int(keep.sum()) + len(extra[1]) != len(old_events) or set(old_events[keep]) != set(old_events):
                raise ValueError("Replacement must preserve the total window count and all original events.")
            train = tuple(field[keep] for field in train)
            replacement = {"seed": REPLACEMENT_SEED, "removed_indices": removed.tolist(), "windows_added": len(extra[1]),
                           "removed_by_year": {year: int(np.char.startswith(old_events[removed], year).sum())
                                               for year in ("2019", "2021")}}
        train = tuple(np.concatenate(fields) for fields in zip(train, extra, strict=True))
    sets = {"validation": validation, **tests}
    masks = {split: far_mask(data) for split, data in sets.items()}
    summary = {"steps": args.steps, "batch_size": 8, "wind_vector": args.wind, "expanded": args.expanded,
               "train": describe(train), "far_precision_target": PRECISION_TARGET,
               "data": {split: {**describe(data), "far_positive_pixels": int(((data[1] == 1) & masks[split]).sum())}
                        for split, data in sets.items()}, "models": {}}
    if extra_manifest is not None:
        summary["extra_training_sample"] = extra_manifest
    if replacement is not None:
        summary["replacement"] = replacement
    for days in dict.fromkeys(args.days):
        name = f"{days}_day"
        reuse_control = days == 5 and not args.expanded and args.steps == STEPS
        loaders = {split: DataLoader(tensors(data[0], data[1], days), batch_size=8) for split, data in tests.items()}
        rows = []
        for seed in SEEDS:
            run = output / name / f"seed_{seed}"
            run.mkdir(parents=True, exist_ok=True)
            source = control / f"seed_{seed}" if reuse_control else run
            weights, val_path = source / f"{name}.pt", source / f"{name}_scores.npy"
            if not reuse_control and not (weights.is_file() and val_path.is_file()):
                print(f"Training {days}-day model, seed {seed}", flush=True)
                train_variant(days, train, validation, device, seed=seed, out=run, max_steps=args.steps,
                              model_factory=model_factory)
            val_scores = np.load(val_path, mmap_mode="r")
            threshold = target_point(val_scores, validation[1], masks["validation"])["threshold"]
            row = {"seed": seed, "validation": report_scores(val_scores, validation, masks["validation"], threshold)}
            if reuse_control and row["validation"]["ap_new"] != previous[seed]:
                raise ValueError(f"The five-day checkpoint for seed {seed} differs from its earlier evaluation.")
            model = model_factory().to(device)
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            for split, loader in loaders.items():
                scores = predict(model, loader, device, amp)
                np.save(run / f"test_{split}_scores.npy", scores)
                row[split] = report_scores(scores, tests[split], masks[split], threshold)
                print(f"{name} seed {seed}, {split}: far AP {row[split]['far_ap_new']:.5f}, "
                      f"far recall at 10% precision {row[split]['far_curve_at_target']['recall']:.3%}", flush=True)
            rows.append(row)
        summary["models"][name] = {"seeds": rows, "mean": {
            split: {key: (mean(row[split][key] for row in rows) if key != "far_curve_at_target" else {
                field: mean(row[split][key][field] for row in rows) for field in ("precision", "recall")
            }) for key in rows[0][split]} for split in sets
        }}
        save(summary, output)


if __name__ == "__main__":
    main()
