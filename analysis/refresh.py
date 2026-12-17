"""Compare archived validation endpoints or refresh diagnostics for one new FP32 export."""

import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path
from statistics import fmean

from .inputs import ROOT, digest, load_validation
from src.metrics import compute_metrics, scores_from_counts

REV = "c6fa044d4660092b56239b1f1305e8533cc1ec9c"
SEEDS = (42, 43, 44, 101, 202, 303)
METRICS = ("ap", "new_ap", "recall_0.01", "f1", "brier")
OUT = ROOT / "results/reliability"


def archived(name):
    path = f"results/phase10_final/{name}.csv"
    data = subprocess.check_output(["git", "show", f"{REV}:{path}"], cwd=ROOT)
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def checked(row):
    """Reject incompatible label populations, malformed counts and inconsistent scores."""
    for prefix, valid, fires in (("", 7500385, 102594), ("new_", 7342003, 83088)):
        tp, fp, fn, tn = [int(row[prefix + k]) for k in ("tp", "fp", "fn", "tn")]
        if min(tp, fp, fn, tn) < 0 or tp + fn != fires or tp + fp + fn + tn != valid:
            raise ValueError("Unexpected validation population")
        for key, value in scores_from_counts(tp, fp, fn).items():
            if not math.isclose(float(row[prefix + key]), value, abs_tol=1e-8):
                raise ValueError(f"Inconsistent {prefix}{key}")
    values = {k: float(row[k]) for k in METRICS}
    if int(row["alerts_0.01"]) != 75003 or not all(0 <= v <= 1 for v in values.values()):
        raise ValueError("Incompatible alert budget or metric")
    return values


def paired(rows):
    runs = {}
    for row in rows:
        if row["arm"] not in ("T0", "T1", "T2"):
            continue
        seed = int(row["seed"])
        key = row["arm"], seed
        if key in runs or row["policy"] != "terminal" or int(row["steps"]) != 6552:
            raise ValueError("Duplicate seed or unmatched checkpoint policy / steps")
        runs[key] = checked(row)
    if set(runs) != {(arm, seed) for arm in ("T0", "T1", "T2") for seed in SEEDS}:
        raise ValueError("Need all six matched seeds for each transfer arm")
    summary = {}
    for k in METRICS:
        values = {arm: [runs[arm, s][k] for s in SEEDS] for arm in ("T0", "T1", "T2")}
        delta = [a - b for a, b in zip(values["T2"], values["T0"], strict=True)]
        summary[k] = dict(means={arm: fmean(v) for arm, v in values.items()},
                          T2_minus_T0=fmean(delta), paired_deltas=delta,
                          improved=sum(d < 0 if k == "brier" else d > 0 for d in delta))
    return summary


def review():
    ensembles = {r["group"]: checked(r) for r in archived("ensembles")}
    delta = {k: ensembles["trio_A1"][k] - ensembles["trio"][k] for k in METRICS}
    spatial = [r for r in archived("spatial") if r["region"] == "outside_far"
               and r["name"] in {f"T2_{s}" for s in SEEDS[:3]}]
    if (sorted(r["name"] for r in spatial) != ["T2_42", "T2_43", "T2_44"]
            or any(int(r["positives"]) != 4725 for r in spatial)):
        raise ValueError("Unexpected distant outer assessment population")
    return dict(source_commit=REV, scope="Archived validation metrics, no map replay or test",
                full_validation=dict(tiles=1877, threshold_for_f1=0.5, alerts_at_1pct=75003,
                                     paired_seeds=SEEDS, steps=6552, transfer=paired(archived("transfer")),
                                     exploratory_ensembles=ensembles, trio_A1_minus_trio=delta),
                assessment=dict(tiles=625, group="new fire, outside center and >5 pixels from fire",
                                positives=4725, pooled_budget=0.01,
                                recall={r["name"]: float(r["recall"]) for r in spatial}))


def reference(name, path):
    if path:
        row = json.loads(path.read_text(encoding="utf-8-sig"))
        if row["run_id"] != name or float(row["threshold"]) != 0.5:
            raise ValueError("Expected the named run at threshold 0.5")
        return row
    matches = [r for table, key in (("ensembles", "group"), ("transfer", "name"))
               for r in archived(table) if r[key] == name]
    if len(matches) != 1:
        raise ValueError("Provide a full validation reference for this new run")
    checked(matches[0])
    return matches[0]


def verify(p, labels, prev, ref):
    import numpy as np
    from .reliability import validate

    p = validate(p, labels, prev)
    if p.dtype != np.float32:
        raise ValueError("Use original FP32 probabilities")
    metrics = compute_metrics(p, labels, threshold=0.5)
    if (any(metrics[key] != int(ref[key]) for key in ("tp", "fp"))
            or not math.isclose(metrics["auc_pr"], float(ref["ap"]), abs_tol=1e-8, rel_tol=0)):
        raise ValueError("Full validation mismatch: check row order, run and checkpoint")
    if "new_ap" in ref:
        new = compute_metrics(p, labels, valid=(prev == 0))
        if not math.isclose(new["auc_pr"], float(ref["new_ap"]), abs_tol=1e-8, rel_tol=0):
            raise ValueError("New-fire AP mismatch")
    return p, metrics


def refresh(name, path, ref, destination):
    import numpy as np
    from scipy.special import expit
    from src.metrics import average_precision, best_f1_threshold
    from .budget import budget_rows
    from .figures import plot_study
    from .overlap import separate
    from .reliability import calibration, partition
    from .strata import make_strata
    from .study import fit_scaling, logits, operating_point, summarize

    data = ROOT / "data/processed"
    prev, y, manifest = load_validation(data)
    p, full = verify(np.load(path, mmap_mode="r", allow_pickle=False), y, prev, ref)
    initial, held = partition(len(y))
    x = np.load(data / "val_x.npy", mmap_mode="r")
    fit, groups, _ = separate(x, initial, held)
    prior = json.loads((OUT / "study/protocol.json").read_text(encoding="utf-8"))
    for key, ix in (("fit", fit), ("assessment", held)):
        if hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest() != prior["index_sha256"][key]:
            raise ValueError("Split changed since the original study")
    if digest(data / "train_x.npy") != prior["train_x_sha256"]:
        raise ValueError("Expected original NDWS training data for environmental strata")
    threshold = best_f1_threshold(p[fit], y[fit])[0]
    slope, intercept = fit_scaling(p[fit], y[fit])
    q, target, today = p[held].astype(float), y[held], prev[held]
    scaled = expit(slope * logits(q) + intercept)
    valid = target != -1
    masks, cuts = make_strata(data, held, today, target)
    populations = {"overall": valid, "new_fire": valid & (today == 0)}
    results, strata = {}, {}
    alert = q >= threshold
    for area, mask in populations.items():
        scores, labels = q[mask], target[mask]
        raw, bins = calibration(scores, labels)
        calibrated, scaled_bins = calibration(scaled[mask], labels)
        f1, recall, fp = operating_point(scores, labels, .5)
        results[area] = dict(ap=average_precision(scores, labels), raw=raw, scaled=calibrated,
                             fixed=dict(f1=f1, recall=recall, fp=fp), threshold=threshold,
                             raw_bins=bins, scaled_bins=scaled_bins,
                             **summarize(alert, target, mask, groups[held]))
        strata[area] = {}
        for key, subset in masks.items():
            if area == "overall" and key.startswith(("location/", "distance/")):
                continue
            selected = mask & subset
            if (selected & (target == 1)).any():
                strata[area][key] = summarize(alert, target, selected, groups[held])
    record = dict(run_id=name, scope="Internal NDWS validation only", sha256=digest(path),
                  dataset=manifest["dataset_fingerprint"], full_at_half=full,
                  fit=len(fit), assessment=len(held), index_sha256=prior["index_sha256"],
                  slope=slope, intercept=intercept, results=results, strata=strata, cuts=cuts,
                  budgets=[row for b in (.01, .02) for row in budget_rows(q, target, today, masks, b)])
    text = json.dumps(record, indent=2, allow_nan=False)
    destination.mkdir(parents=True, exist_ok=False)
    plot_study(destination, results["overall"], q[valid], target[valid], results["overall"])
    (destination / "validation.json").write_text(text + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run")
    parser.add_argument("--prediction", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.run or args.prediction or args.reference:
        if not (args.run and args.prediction and args.out):
            parser.error("Provide --run, --prediction and a new --out directory together")
        refresh(args.run, args.prediction, reference(args.run, args.reference), args.out)
    else:
        path = args.out or OUT / "phase10.json"
        path.write_text(json.dumps(review(), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
