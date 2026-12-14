"""Probability calibration and threshold diagnostics on disjoint validation tiles."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.metrics import average_precision, best_f1_threshold, bootstrap_ci, scores_from_counts
from .inputs import BASELINES, check_replay, load_prediction, load_validation

SEED = 2026
N_BINS = 15


def partition(n):
    """Match Sənan's 2026 split. Keep every pixel of a tile on the same side."""
    if n < 3:
        raise ValueError("Need at least three tiles")
    order = np.random.default_rng(SEED).permutation(n)
    return np.sort(order[n // 3:]), np.sort(order[:n // 3])


def validate(p, y, previous):
    if p.ndim == 4 and p.shape[1] == 1:
        p = p[:, 0]
    if p.ndim != 3 or p.shape != y.shape or previous.shape != y.shape:
        raise ValueError("Expected matching (N,H,W) maps or scores with a singleton channel")
    if p.dtype.kind != "f" or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Expected finite floating point probabilities in [0,1]")
    if not np.isin(y, [-1, 0, 1]).all() or not np.isin(previous, [-1, 0, 1]).all():
        raise ValueError("Expected raw fire masks with values -1, 0, 1")
    return p


def calibration(p, y, n_bins=N_BINS):
    """Binary fire probability, pooled across observed pixels, [lo,hi) except final bin."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y)
    if p.ndim != 1 or p.shape != y.shape or not p.size or n_bins < 1:
        raise ValueError("Expected non-empty, aligned observed vectors and positive bin count")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.isin(y, (0, 1)).all():
        raise ValueError("Calibration requires probabilities and observed binary labels")
    edges = np.linspace(0, 1, n_bins + 1)
    index = np.searchsorted(edges[1:-1], p, side="right")
    count = np.bincount(index, minlength=n_bins)
    fire = np.bincount(index, weights=y, minlength=n_bins)
    score = np.bincount(index, weights=p, minlength=n_bins)
    bins = [{"lower": edges[i], "upper": edges[i + 1], "pixels": int(n),
             "fires": int(fire[i]), "mean_score": score[i] / n if n else None,
             "fire_rate": fire[i] / n if n else None} for i, n in enumerate(count)]
    return {"ece": np.abs(score - fire).sum() / len(p),
            "brier": np.mean((p - y) ** 2), "mean_score": p.mean(),
            "fire_rate": y.mean()}, bins


def sweep(p, y, selected):
    """Count ties together. The plot grid never determines the fitted threshold."""
    cuts = np.unique(np.r_[0, np.geomspace(1e-5, 0.1, 61), np.linspace(0.1, 1, 91),
                           0.5, selected])
    index = np.searchsorted(cuts, p, side="right") - 1
    count = np.bincount(index, minlength=len(cuts))[::-1].cumsum()[::-1]
    tp = np.bincount(index[y == 1], minlength=len(cuts))[::-1].cumsum()[::-1]
    return [{"threshold": t, "tp": int(hits), "fp": int(pred - hits),
             "fn": int(tp[0] - hits), **scores_from_counts(hits, pred - hits, tp[0] - hits)}
            for t, pred, hits in zip(cuts, count, tp, strict=True)]


def diagnose(p, y, previous, *, persistence=False, n_boot=1000):
    p = validate(p, y, previous)
    fit, assess = partition(len(y))
    if not np.any(y[fit] == 1):
        raise ValueError("No fire on selection tiles")
    threshold = 0.5 if persistence else best_f1_threshold(p[fit], y[fit])[0]
    # Every assessment, including new-fire, uses the same overall threshold.
    q, target, prev = p[assess].astype(np.float64), y[assess], previous[assess]
    valid = target != -1
    rows, bins, curve = [], [], []
    for area, mask in (("overall", valid), ("new_fire", valid & (prev == 0))):
        labels, scores = target[mask], q[mask]
        if not np.any(labels == 1):
            raise ValueError(f"No observed fire for {area} assessment")
        stats, reliability = calibration(scores, labels)
        bins.extend({"population": area, **r} for r in reliability)
        curve.extend({"population": area, **r} for r in sweep(scores, labels, threshold))
        ap = average_precision(scores, labels)
        if persistence:
            # Binary persistence has one operating point, including no alerts on new-fire.
            policies = [("fixed", 0.5)]
        else:
            policies = [("fixed", 0.5), ("fit_f1", threshold)]
        for policy, t in policies:
            ci = bootstrap_ci(q, target, mask, t, n_boot=n_boot, seed=SEED)
            tp = int(np.count_nonzero((scores >= t) & (labels == 1)))
            fp = int(np.count_nonzero(scores >= t)) - tp
            fn = int(labels.sum()) - tp
            rows.append({"population": area, "policy": policy, "threshold": t,
                         "pixels": len(labels), "tp": tp, "fp": fp, "fn": fn,
                         "tn": len(labels) - tp - fp - fn,
                         **scores_from_counts(tp, fp, fn),
                         "f1_lo": ci["f1"][0], "f1_hi": ci["f1"][1],
                         "recall_lo": ci["recall"][0], "recall_hi": ci["recall"][1],
                         "ap": ap, **stats})
    return rows, bins, curve


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--source", choices=("baseline", "handoff", "replay"), default="baseline")
    parser.add_argument("--directory", type=Path, help="Extracted handoff or FP32 replay root")
    parser.add_argument("--runs", nargs="+", help="Run IDs to process")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.source != "baseline" and not args.directory:
        parser.error("Provide --directory for the selected source")
    if args.source == "replay" and not args.runs:
        parser.error("List the available FP32 run IDs with --runs")
    prev, y, manifest = load_validation(args.data)
    fit, assess = partition(len(y))
    names = args.runs or (BASELINES if args.source == "baseline" else
                          [run["run_id"] for run in manifest["runs"]])
    if len(names) != len(set(names)):
        parser.error("Duplicate runs")
    folder = args.directory or Path("handoff/baselines")
    out = args.out or Path("results/reliability") / args.source
    record = {"scope": "internal validation diagnostics only", "source": args.source,
              "dataset_fingerprint": manifest["dataset_fingerprint"], "tile_seed": SEED,
              "fit_tiles": len(fit), "assessment_tiles": len(assess),
              "assessment_index_sha256": hashlib.sha256(assess.astype("<i8").tobytes()).hexdigest(),
              "equal_width_bins": N_BINS, "bootstrap_draws": 1000, "runs": {}}
    tables = {"summary": [], "bins": [], "curves": []}
    if args.source == "baseline":
        record["baseline_export"] = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    for name in names:
        p, sha = load_prediction(folder, name, manifest, args.source)
        if args.source == "replay":
            check_replay(validate(p, y, prev), y, name)
        diagnostics = diagnose(p, y, prev, persistence=name == "persistence")
        record["runs"][name] = {"sha256": sha, "dtype": p.dtype.name}
        for table, rows in zip(tables.values(), diagnostics, strict=True):
            table.extend({"run_id": name, **row} for row in rows)
        print(f"{name} ({p.dtype}): {len(assess)} assessment tiles", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    (out / "protocol.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    from .figures import plot
    plot(out, tables, record)


if __name__ == "__main__":
    main()
