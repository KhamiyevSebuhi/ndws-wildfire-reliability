"""Explore spatial score calibration with fixed screening and pooled alert budgets."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from src.data import fire_distances
from src.metrics import average_precision
from .budget import RUNS, budget_rows
from .inputs import load_prediction, load_validation
from .overlap import matched_counts, matched_windows, separate
from .reliability import SEED, calibration, partition, validate
from .study import fit_scaling, logits


def regions(prev):
    """Input-only pixel groups. Never use next-day labels to assign a group."""
    d = fire_distances(prev)
    h, w = prev.shape[-2:]
    center = np.zeros((h, w), dtype=bool)
    center[h // 4:3 * h // 4, w // 4:3 * w // 4] = True
    neighboring = d <= np.float32(np.sqrt(2))
    masks = {"location/center": center, "location/outside": ~center,
             "distance/over_5px": (d > 5) & np.isfinite(d)}
    groups = {"current_fire": prev == 1}
    for location in ("center", "outside"):
        clear = masks["location/" + location] & (prev == 0)
        for name, band in (("near", neighboring), ("middle", ~neighboring & (d <= 5)),
                           ("far", masks["distance/over_5px"])):
            groups[location + "/" + name] = clear & band
    return groups, masks


def fit_groups(scores, y, groups, min_count=100):
    """Use the pooled fit for unknown inputs and insufficiently supported groups."""
    params = {"pooled": fit_scaling(scores, y)}
    for name, mask in groups.items():
        obs = mask & (y != -1)
        sample = y[obs]
        hits = int(sample.sum())
        if min(hits, len(sample) - hits) >= min_count and np.ptp(scores[obs]) > 0:
            params[name] = fit_scaling(scores[obs], sample)
    return params


def transform(scores, groups, params):
    z = logits(scores)
    slope, intercept = params["pooled"]
    result = slope * z + intercept
    for name, mask in groups.items():
        if name in params:
            slope, intercept = params[name]
            result[mask] = slope * z[mask] + intercept
    return expit(result)


def measure(q, target, prev, masks):
    valid = target != -1
    new = valid & (prev == 0)
    stats, _ = calibration(q[valid], target[valid])
    stats["ap"] = average_precision(q[valid], target[valid])
    stats["ap_new"] = average_precision(q[new], target[new])
    for pct in (1, 2):
        rows = budget_rows(q, target, prev, masks, pct / 100)
        stats[f"top_{pct}pct"] = {r["group"]: {key: r[key] for key in
                                  ("alerts", "tp", "fp", "recall", "precision", "f1")} for r in rows}
    return stats


def paired_summary(counts):
    """Resample whole pairs, keeping both views and all seeds together."""
    total = counts.sum(axis=0)
    if total[1] <= 0:
        raise ValueError("No matched fire pixels")
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(counts), size=(1000, len(counts)))
    sampled = counts[draws].sum(axis=1)
    positive = sampled[:, 1] > 0
    gap = (sampled[positive, 2] - sampled[positive, 3]) / sampled[positive, 1]
    return dict(pairs=len(counts), positive_pairs=int((counts[:, 1] > 0).sum()),
                pixels=int(total[0]), fires=int(total[1]), center_tp=total[2], outside_tp=total[3],
                center_fp=total[4], outside_fp=total[5], center_recall=total[2] / total[1],
                outside_recall=total[3] / total[1], gap=(total[2] - total[3]) / total[1],
                gap_interval=np.quantile(gap, [.025, .975]).tolist())


def study(data, handoff, out):
    previous, y, manifest = load_validation(data)
    x = np.load(data / "val_x.npy", mmap_mode="r")
    initial, assess = partition(len(y))
    fit, groups, _ = separate(x, initial, assess)
    pairs = matched_windows(x, assess, groups)
    fit_masks, _ = regions(previous[fit])
    eval_masks, masks = regions(previous[assess])
    with (out / "summary.csv").open(encoding="utf-8") as stream:
        thresholds = {r["run_id"]: float(r["threshold"]) for r in csv.DictReader(stream)
                      if r["population"] == "overall"}
    result = {"scope": "exploratory internal validation", "fit_tiles": len(fit),
              "assessment_tiles": len(assess), "matched": {}, "calibration": {}}
    paired = []
    for name in RUNS:
        baseline = name == "logreg_nbr"
        folder = handoff / ("baselines" if baseline else "validation_v2")
        p, sha = load_prediction(folder, name, manifest, "baseline" if baseline else "handoff")
        p = validate(p, y, previous)
        counts = matched_counts(pairs, previous, y, p, thresholds[name])
        result["matched"][name] = paired_summary(counts.astype(float))
        if baseline:
            continue
        paired.append(counts)
        params = fit_groups(p[fit], y[fit], fit_masks)
        runs = result["calibration"][name] = dict(sha256=sha, parameters=params)
        for key, masks_for_fit in (("pooled", {}), ("spatial", eval_masks)):
            q = transform(p[assess], masks_for_fit, params)
            runs[key] = measure(q, y[assess], previous[assess], masks)
        # Separate policy experiment on the original model ranking. The floor
        # is a fixed illustration at both budgets, never selected by F1.
        runs["outer_far_reserve"] = {"share": .10}
        for pct in (1, 2):
            rows = budget_rows(p[assess], y[assess], previous[assess], masks,
                               pct / 100, reserve=.10)
            runs["outer_far_reserve"][f"top_{pct}pct"] = {
                r["group"]: {k: r[k] for k in ("alerts", "tp", "fp", "recall", "precision", "f1")}
                for r in rows}
        print(name, runs["pooled"]["brier"], runs["spatial"]["brier"], flush=True)
    result["matched"]["unet_mean"] = paired_summary(np.mean(paired, axis=0))
    (out / "spatial.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--handoff", type=Path, default=Path("handoff"))
    parser.add_argument("--out", type=Path, default=Path("results/reliability/study"))
    args = parser.parse_args()
    study(args.data, args.handoff, args.out)
