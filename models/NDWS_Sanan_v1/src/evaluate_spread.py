"""Compare saved validation heatmaps on observed new-fire pixels."""
import argparse
import json
from pathlib import Path

import numpy as np

from .constants import PREV_FIRE_IDX
from .data import fire_distances, load_split
from .metrics import best_f1_threshold, compute_metrics


def top_one_percent(scores, tie_order):
    count = max(1, len(tie_order) // 100)
    # Shared seeded ordering makes ties reproducible even for distance-only scores.
    shuffled = scores[tie_order]
    cutoff = np.partition(shuffled, len(shuffled) - count)[-count]
    above = shuffled > cutoff
    tied = np.flatnonzero(shuffled == cutoff)[:count - int(above.sum())]
    return np.concatenate((tie_order[above], tie_order[tied]))


def compare(name, scores, labels, groups, tie_order):
    threshold, _ = best_f1_threshold(scores, labels)
    metrics = compute_metrics(scores, labels, threshold=threshold)
    selected = top_one_percent(scores, tie_order)
    hits = int(labels[selected].sum())
    far_hits = int(np.count_nonzero(labels[selected] & groups["over_5px"][selected]))
    print(f"\n{name}: AP-new={metrics['auc_pr']:.4f} F1-new={metrics['f1']:.4f} "
          f"threshold={threshold:.6f} | top 1%: {hits}/{len(selected)} alerts correct "
          f"({far_hits} over 5px)")
    far_order = tie_order[groups["over_5px"][tie_order]]
    if len(far_order):
        far_selected = top_one_percent(scores, far_order)
        print(f"Far-only top 1%: {int(labels[far_selected].sum())}/{len(far_selected)} alerts correct")
    predicted = scores >= threshold
    print("region           pixels     fire       TP       FP       FN  precision   recall")
    for region, mask in groups.items():
        actual = labels[mask]
        pred = predicted[mask]
        tp = np.count_nonzero(pred & actual)
        fp = np.count_nonzero(pred & ~actual)
        fn = np.count_nonzero(~pred & actual)
        precision = tp / (tp + fp) if tp + fp else float("nan")
        recall = tp / (tp + fn) if tp + fn else float("nan")
        print(f"{region:14} {mask.sum():8d} {actual.sum():8d} {tp:8d} {fp:8d} {fn:8d}"
              f" {precision:10.4f} {recall:8.4f}")


def report_tile_metrics(scores, y, eligible, tie_order):
    """Distinguish localization within a tile from alert allocation across tiles."""
    recalls = []
    new_counts = ((y == 1) & eligible).sum(axis=(1, 2))
    for tile in np.flatnonzero(new_counts):
        tile_eligible = eligible[tile]
        tile_scores = scores[tile][tile_eligible]
        selected = top_one_percent(tile_scores, np.arange(len(tile_scores)))
        hits = np.count_nonzero(y[tile][tile_eligible][selected] == 1)
        recalls.append(hits / new_counts[tile])

    tile_ids = np.repeat(np.arange(len(y)), eligible.sum(axis=(1, 2)))
    alerts = top_one_percent(scores[eligible], tie_order)
    zero_growth_alerts = np.count_nonzero(new_counts[tile_ids[alerts]] == 0)
    print(f"Within-tile top 1%: mean recall {np.mean(recalls):.4f} ({len(recalls)} positive tiles)")
    print(f"Global top 1%: {zero_growth_alerts}/{len(alerts)} alerts on tiles with no observed new fire")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", default=[
        "runs/unet_focal", "runs/unet_focal_attention", "runs/unet_focal_multiscale"])
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--checkpoint-holdout", action="store_true",
                        help="Score AP-new-selected predictions on shared held-out validation tiles.")
    parser.add_argument("--mean-ensemble", action="store_true",
                        help="Also evaluate the equal-weight mean of the listed runs.")
    parser.add_argument("--ensemble-weights", action="append", type=float, nargs="+", default=[],
                        metavar="WEIGHT", help="Evaluate one weighted mean in run order. Repeat to compare.")
    parser.add_argument("--far-ensemble-weights", action="append", type=float, nargs="+", default=[],
                        metavar="WEIGHT",
                        help="Use these weights over 5px from observed fire, and equal weights elsewhere.")
    args = parser.parse_args()
    weighting = {f"weighted_ensemble ({', '.join(map(str, weights))})": weights
                 for weights in args.ensemble_weights}
    far_weighting = {f"far_ensemble ({', '.join(map(str, weights))})": weights
                     for weights in args.far_ensemble_weights}
    if args.mean_ensemble or far_weighting:
        weighting = {"mean_ensemble": [1.0] * len(args.runs), **weighting}
    weighting.update(far_weighting)
    if weighting and (len(args.runs) < 2 or len(set(map(Path, args.runs))) != len(args.runs)):
        parser.error("Ensembles need at least two runs with no repeated entries.")
    for weights in weighting.values():
        if len(weights) != len(args.runs):
            parser.error("Supply one ensemble weight per run.")
        if not np.isfinite(sum(weights)) or min(weights) < 0 or sum(weights) <= 0:
            parser.error("Ensemble weights must be finite and nonnegative with a positive total.")
    x, y = load_split("val", args.data_dir)
    full_shape = y.shape
    holdout = slice(None)
    if args.checkpoint_holdout:
        partitions = [json.loads((Path(run) / "metrics.json").read_text(encoding="utf-8"))["holdout_tiles"]
                      for run in args.runs]
        holdout = partitions[0]
        if any(partition != holdout for partition in partitions[1:]):
            parser.error("Checkpoint audits must use the same held-out validation tiles.")
        print(f"Held-out validation tiles: {len(holdout)}")
    y = y[holdout]
    previous = x[holdout, PREV_FIRE_IDX]
    eligible = (previous == 0) & (y != -1)
    labels = y[eligible] == 1
    if not labels.any():
        raise ValueError("Validation has no observed new-fire positives.")
    distance = fire_distances(previous)[eligible]
    height, width = y.shape[-2:]
    center = np.zeros((height, width), dtype=bool)
    center[height//4:height-height//4, width//4:width-width//4] = True
    center = np.broadcast_to(center, y.shape)[eligible]
    groups = {
        "adjacent": distance <= np.float32(np.sqrt(2)),
        "to_5px": (distance > np.float32(np.sqrt(2))) & (distance <= 5),
        "over_5px": (distance > 5) & np.isfinite(distance),
        "no_fire_tile": np.isinf(distance),
        "center": center,
        "outside_center": ~center,
    }
    tie_order = np.random.default_rng(42).permutation(len(labels))
    compare("distance", 1 / (1 + distance), labels, groups, tie_order)
    ensembles = {name: np.zeros(labels.shape, dtype=np.float64) for name in weighting}
    for index, run in enumerate(args.runs):
        prediction_dir = Path(run) / "selected_by_ap_new" if args.checkpoint_holdout else Path(run)
        scores = np.load(prediction_dir / "val_pred.npy", mmap_mode="r")
        if scores.shape != full_shape:
            raise ValueError(f"{run}: expected scores shaped {full_shape}, got {scores.shape}")
        scores = scores[holdout]
        eligible_scores = scores[eligible]
        compare(Path(run).name, eligible_scores, labels, groups, tie_order)
        if args.checkpoint_holdout:
            report_tile_metrics(scores, y, eligible, tie_order)
        for name, weights in weighting.items():
            ensembles[name] += np.multiply(eligible_scores, weights[index], dtype=np.float64)
    for name, scores in ensembles.items():
        scores /= sum(weighting[name])
    for name, scores in ensembles.items():
        if name in far_weighting:
            np.copyto(scores, ensembles["mean_ensemble"], where=~groups["over_5px"])
        compare(name, scores, labels, groups, tie_order)


if __name__ == "__main__":
    main()
