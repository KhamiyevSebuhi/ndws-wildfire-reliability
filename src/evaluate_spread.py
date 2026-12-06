"""Compare saved validation heatmaps on observed new-fire pixels."""
import argparse
from pathlib import Path

import numpy as np

from .constants import PREV_FIRE_IDX
from .data import load_split
from .metrics import best_f1_threshold, compute_metrics


def fire_distances(previous):
    distance = np.full(previous.shape, np.inf, dtype=np.float32)
    height, width = previous.shape[-2:]
    rows = np.arange(height, dtype=np.float32)
    cols = np.arange(width, dtype=np.float32)
    row_offsets = (rows[:, None] - rows[None, :]) ** 2
    col_offsets = (cols[:, None] - cols[None, :]) ** 2
    for index, tile in enumerate(previous):
        fire = tile == 1
        if fire.any():
            # Minimize squared horizontal distance within each source row,
            # then add squared vertical distance and minimize over source rows.
            horizontal = np.where(fire[:, None, :], col_offsets, np.inf).min(axis=-1)
            squared = (row_offsets[:, :, None] + horizontal[None, :, :]).min(axis=1)
            distance[index] = np.sqrt(squared)
    return distance


def compare(name, scores, labels, groups, tie_order):
    threshold, _ = best_f1_threshold(scores, labels)
    metrics = compute_metrics(scores, labels, threshold=threshold)
    count = max(1, len(scores) // 100)
    # Shared seeded ordering makes ties reproducible even for distance-only scores.
    shuffled = scores[tie_order]
    cutoff = np.partition(shuffled, len(scores) - count)[-count]
    above = shuffled > cutoff
    tied = np.flatnonzero(shuffled == cutoff)[:count - int(above.sum())]
    selected = np.concatenate((tie_order[above], tie_order[tied]))
    hits = int(labels[selected].sum())
    far_hits = int(np.count_nonzero(labels[selected] & groups["over_5px"][selected]))
    print(f"\n{name}: AP-new={metrics['auc_pr']:.4f} F1-new={metrics['f1']:.4f} "
          f"threshold={threshold:.6f} | top 1%: {hits}/{count} alerts correct "
          f"({far_hits} over 5px)")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", default=[
        "runs/unet_focal", "runs/unet_focal_attention", "runs/unet_focal_multiscale"])
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--mean-ensemble", action="store_true",
                        help="Also evaluate the equal-weight mean of the listed runs.")
    parser.add_argument("--ensemble-weights", action="append", type=float, nargs="+", default=[],
                        metavar="WEIGHT", help="Evaluate one weighted mean in run order. Repeat to compare.")
    args = parser.parse_args()
    weighting = {f"weighted_ensemble ({', '.join(map(str, weights))})": weights
                 for weights in args.ensemble_weights}
    if args.mean_ensemble:
        weighting = {"mean_ensemble": [1.0] * len(args.runs), **weighting}
    if weighting and (len(args.runs) < 2 or len(set(map(Path, args.runs))) != len(args.runs)):
        parser.error("Ensembles need at least two runs with no repeated entries.")
    for weights in weighting.values():
        if len(weights) != len(args.runs):
            parser.error("Supply one ensemble weight per run.")
        if not np.isfinite(sum(weights)) or min(weights) < 0 or sum(weights) <= 0:
            parser.error("Ensemble weights must be finite and nonnegative with a positive total.")
    x, y = load_split("val", args.data_dir)
    previous = x[:, PREV_FIRE_IDX]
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
        scores = np.load(Path(run) / "val_pred.npy", mmap_mode="r")
        if scores.shape != y.shape:
            raise ValueError(f"{run}: expected scores shaped {y.shape}, got {scores.shape}")
        eligible_scores = scores[eligible]
        compare(Path(run).name, eligible_scores, labels, groups, tie_order)
        for name, weights in weighting.items():
            ensembles[name] += np.multiply(eligible_scores, weights[index], dtype=np.float64)
    for name, scores in ensembles.items():
        scores /= sum(weighting[name])
        compare(name, scores, labels, groups, tie_order)


if __name__ == "__main__":
    main()
