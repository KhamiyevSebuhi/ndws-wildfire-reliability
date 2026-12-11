"""Choose pixel-region decision thresholds on NDWS validation and freeze them for test."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from src.data import load_split
from src.metrics import scores_from_counts
from .ndws_factor_attention import SEEDS
from .ndws_persistence_spread_heads import CONTROL, RECALL_TARGET, at_recall
from .ndws_precision_diagnostics import group_pixels


OUT = Path("results/ndws_distance_thresholds.json")
REGIONS = ("active_today", "new_within_5px", "new_over_5px", "fallback")
REGION_MAP = np.array([0, 1, 1, 2, 3, 3], dtype=np.uint8)


def decision_counts(scores, labels, groups, thresholds):
    valid = labels != -1
    positive = labels == 1
    alert = (scores >= thresholds[groups]) & valid
    hits = np.bincount(groups[alert & positive], minlength=len(REGIONS))
    false = np.bincount(groups[alert & ~positive], minlength=len(REGIONS))
    missed = np.bincount(groups[positive & ~alert], minlength=len(REGIONS))

    def metrics(tp, fp, fn):
        return {"tp": int(tp), "fp": int(fp), "fn": int(fn), **scores_from_counts(tp, fp, fn)}

    return {"overall": metrics(hits.sum(), false.sum(), missed.sum()), "regions": {
        name: metrics(hits[i], false[i], missed[i]) for i, name in enumerate(REGIONS)
    }}


def candidates(scores, positive, global_threshold, grid_points):
    true_scores = np.sort(scores[positive])
    false_scores = np.sort(scores[~positive])
    if true_scores.size == 0:
        return np.array([1.01, global_threshold]), np.zeros(2, dtype=np.int64), np.array([
            0, false_scores.size - np.searchsorted(false_scores, global_threshold),
        ])
    cuts = np.quantile(true_scores, np.linspace(0, 1, grid_points), method="nearest")
    thresholds = np.unique(np.r_[1.01, global_threshold, cuts])[::-1]
    tp = true_scores.size - np.searchsorted(true_scores, thresholds)
    fp = false_scores.size - np.searchsorted(false_scores, thresholds)
    return thresholds, tp, fp


def choose_thresholds(scores, labels, groups, global_threshold, *, preserve_far_precision=False, grid_points=201):
    baseline = decision_counts(scores, labels, groups, np.full(len(REGIONS), global_threshold))
    valid = labels != -1
    options = []
    for i in range(3):
        region = valid & (groups == i)
        options.append(candidates(scores[region], labels[region] == 1, global_threshold, grid_points))
    (active_thr, active_tp, active_fp), (near_thr, near_tp, near_fp), (far_thr, far_tp, far_fp) = options
    baseline_far = baseline["regions"]["new_over_5px"]
    if preserve_far_precision:
        # Compare the two precision ratios by cross-multiplication to retain exact ties.
        allowed = far_tp * (baseline_far["tp"] + baseline_far["fp"]) >= baseline_far["tp"] * (far_tp + far_fp)
        far_thr, far_tp, far_fp = far_thr[allowed], far_tp[allowed], far_fp[allowed]
    fallback_tp = baseline["regions"]["fallback"]["tp"]
    required = np.maximum(baseline_far["tp"],
                          baseline["overall"]["tp"] - fallback_tp - active_tp[:, None] - near_tp[None, :])
    far_index = np.searchsorted(far_tp, required)
    feasible = far_index < len(far_tp)
    a, n = np.nonzero(feasible)
    f = far_index[a, n]
    fp = active_fp[a] + near_fp[n] + far_fp[f]
    tp = active_tp[a] + near_tp[n] + far_tp[f]
    distance = abs(active_thr[a] - global_threshold) + abs(near_thr[n] - global_threshold) + abs(far_thr[f] - global_threshold)
    best = np.lexsort((distance, -tp, fp))[0]
    thresholds = np.array([active_thr[a[best]], near_thr[n[best]], far_thr[f[best]], global_threshold])
    actual = decision_counts(scores, labels, groups, thresholds)
    actual_far = actual["regions"]["new_over_5px"]
    if (actual["overall"]["tp"] < baseline["overall"]["tp"]
            or actual_far["tp"] < baseline_far["tp"]
            or actual["overall"]["fp"] > baseline["overall"]["fp"]
            or (preserve_far_precision and actual_far["precision"] < baseline_far["precision"])):
        raise ValueError("The region thresholds failed the recall or false-positive constraints.")
    return thresholds, baseline, actual


def aggregate(rows):
    return {split: {mode: {
        "overall": {key: mean(row[split][mode]["overall"][key] for row in rows)
                    for key in rows[0][split][mode]["overall"]},
        "regions": {name: {key: mean(row[split][mode]["regions"][name][key] for row in rows)
                           for key in rows[0][split][mode]["regions"][name]} for name in REGIONS},
    } for mode in ("global", "regional")} for split in ("validation", "test")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preserve-far-precision", action="store_true",
                        help="Keep validation far precision at or above the global threshold's precision.")
    parser.add_argument("--grid-points", type=int, default=201, help="Positive-score quantiles per region.")
    args = parser.parse_args()
    if not 2 <= args.grid_points <= 1001:
        parser.error("--grid-points must be between 2 and 1001")
    output = OUT.with_stem(f"{OUT.stem}_precision_guard") if args.preserve_far_precision else OUT
    raw_val, val_labels = load_split("val")
    raw_test, test_labels = load_split("test")
    val_groups = REGION_MAP[group_pixels(raw_val)]
    test_groups = REGION_MAP[group_pixels(raw_test)]
    rows = []
    for seed in SEEDS:
        run = CONTROL / f"seed_{seed}"
        val_scores = np.load(run / "val_scores.npy", mmap_mode="r")
        test_scores = np.load(run / "test_scores.npy", mmap_mode="r")
        threshold = at_recall(val_scores, val_labels)["threshold"]
        regional, val_global, val_regional = choose_thresholds(
            val_scores, val_labels, val_groups, threshold, preserve_far_precision=args.preserve_far_precision,
            grid_points=args.grid_points,
        )
        test_global = decision_counts(test_scores, test_labels, test_groups, np.full(len(REGIONS), threshold))
        test_regional = decision_counts(test_scores, test_labels, test_groups, regional)
        # Subtracting the frozen thresholds defines an alternate ranking. The test curve is descriptive only.
        curve = {mode: at_recall(scores, test_labels) for mode, scores in
                 (("global", test_scores), ("regional", test_scores.astype(np.float64) - regional[test_groups]))}
        rows.append({"seed": seed, "global_threshold": threshold,
                     "regional_thresholds": dict(zip(REGIONS, regional.tolist(), strict=True)),
                     "validation": {"global": val_global, "regional": val_regional},
                     "test": {"global": test_global, "regional": test_regional},
                     "descriptive_test_curve_at_target": {name: {k: p[k] for k in ("precision", "recall")}
                                                          for name, p in curve.items()}})
        print(f"Seed {seed}: test precision {test_global['overall']['precision']:.3%} -> "
              f"{test_regional['overall']['precision']:.3%}; recall {test_global['overall']['recall']:.3%} -> "
              f"{test_regional['overall']['recall']:.3%}", flush=True)

    result = {"model": str(CONTROL), "validation_overall_recall_target": RECALL_TARGET,
              "validation_constraint": "preserve both overall and far true positive counts",
              "preserve_far_precision": args.preserve_far_precision, "grid_points": args.grid_points,
              "seeds": rows, "mean": aggregate(rows)}
    result["mean"]["descriptive_test_curve_at_target"] = {name: {
        key: mean(row["descriptive_test_curve_at_target"][name][key] for row in rows) for key in ("precision", "recall")
    } for name in ("global", "regional")}
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)


if __name__ == "__main__":
    main()
