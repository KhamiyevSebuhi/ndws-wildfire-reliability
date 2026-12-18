"""Audit existing NDWS measurements without loading test labels or fitting to test."""

import argparse
import csv
import json
import math
import re
import subprocess
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from src.metrics import average_precision, scores_from_counts
from .inputs import ROOT, load_prediction, load_validation
from .reliability import partition, validate

REVISION = "dd5a5231d6b96cb6ecabc78063a98a794ac84c9d"
SEEDS = (42, 43, 44)
AUX = "runs/aux_count_confirmation"
BENCHMARK = "results/final_model_benchmark/summary.json"


def source(path):
    """Read data blobs from a pinned commit. Never import code from another branch."""
    try:
        return subprocess.check_output(
            ["git", "show", f"{REVISION}:{path}"], cwd=ROOT, encoding="utf-8",
            stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Cannot read {path} at {REVISION}. Fetch the pinned source commit.") from exc


def close(actual, expected, key):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"Inconsistent {key}: {actual} vs {expected}")


def verify_metrics(row):
    """Recompute derived metrics from the four confusion counts."""
    tp, fp, fn, tn = [row[k] for k in ("tp", "fp", "fn", "tn")]
    if any(type(c) is not int or c < 0 for c in (tp, fp, fn, tn)):
        raise ValueError("Invalid pixel counts")
    n = tp + fp + fn + tn
    if n == 0 or n != row["n_valid"] or not 0 <= row["threshold"] <= 1:
        raise ValueError("Invalid support or threshold")
    if not 0 <= row["auc_pr"] <= 1:
        raise ValueError("Invalid average precision")
    close(row["pos_rate"], (tp + fn) / n, "positive rate")
    for k, value in scores_from_counts(tp, fp, fn).items():
        close(row[k], value, k)
    return n, tp + fn


def verify_checkpoint(metrics, expected_tiles):
    if metrics["holdout_tiles"] != expected_tiles:
        raise ValueError("Mismatched validation partition")
    epochs = metrics["history"]
    if [r["epoch"] for r in epochs] != list(range(1, 31)):
        raise ValueError("Incomplete training history")
    selected = max(epochs, key=lambda x: x["val"]["selection_ap_new"])
    if selected["epoch"] != metrics["best_new_epoch"]:
        raise ValueError("AP-new checkpoint mismatch")
    return metrics["holdout_ap_new"]["selected_by_ap_new"]


def read_alerts(text, name, ap):
    """Use the original ranking counts only. Ignore in-sample F1 optimization."""
    section = next((v for v in text.split("\n\n") if v.strip().startswith(name + ":")), "")
    matches = re.search(r"AP-new=([\d.]+).*top 1%: (\d+)/(\d+) alerts correct", section)
    empty = re.search(r"Global top 1%: (\d+)/(\d+) alerts on tiles with no observed new fire", section)
    if not matches or not empty or matches[1] != f"{ap:.4f}":
        raise ValueError(f"Inconsistent holdout log for {name}")
    hits, alerts, zero = int(matches[2]), int(matches[3]), int(empty[1])
    if alerts != int(empty[2]) or alerts != 24431 or hits + zero > alerts:
        raise ValueError("Inconsistent top-1% support")
    return dict(ap_new=ap, alerts=alerts, hits=hits, alerts_on_zero_growth_tiles=zero)


def paired_validation():
    summary = json.loads(source(f"{AUX}/summary.json"))
    tiles = partition(1877)[1].tolist()
    rows = []
    for seed, p in zip(SEEDS, summary["pairs"], strict=True):
        if p["seed"] != seed:
            raise ValueError("Unexpected seed order")
        if seed == 42:
            names = ["unet_focal_distance_checkpoint_audit", "unet_focal_distance_aux_count"]
            log = source(f"runs/{names[1]}/holdout_comparison.txt")
            folder = "runs"
        else:
            names = [f"baseline_seed_{seed}", f"aux_count_seed_{seed}"]
            log = source(f"{AUX}/seed_{seed}_holdout.txt")
            folder = AUX
        row = {"seed": seed}
        for key, name in zip(("baseline", "aux_count"), names, strict=True):
            metrics = json.loads(source(f"{folder}/{name}/metrics.json"))
            ap = verify_checkpoint(metrics, tiles)
            close(ap, p[f"{key}_ap_new"], "AP-new")
            row[key] = read_alerts(log, name, ap)
            row[key]["epoch"] = metrics["best_new_epoch"]
        row["delta_ap_new"] = row["aux_count"]["ap_new"] - row["baseline"]["ap_new"]
        close(row["delta_ap_new"], p["delta_ap_new"], "paired AP-new difference")
        rows.append(row)
    delta = mean(r["delta_ap_new"] for r in rows)
    close(delta, summary["mean_paired_delta_ap_new"], "mean paired difference")
    stats = {}
    for key in ("baseline", "aux_count"):
        values = [r[key]["ap_new"] for r in rows]
        stats[key] = dict(mean_ap_new=mean(values), sd_ap_new=stdev(values))
    return dict(tiles=625, eligible_pixels=2443112, positives=29504, pairs=rows,
                statistics=stats, mean_delta_ap_new=delta)


def input_sensitivity():
    """Audit the validation-only, frozen input perturbations independently of the paired study."""
    log = json.loads(source("runs/ndws_factor_ablation/summary.json"))
    report = {"steps": log["steps"], "tiles": log["validation"]["tiles"],
              "replacement": log["replacement"], "models": {}}
    for name, groups in log["validation"]["models"].items():
        changes = {}
        baseline = None
        for feature, record in groups.items():
            seeds = record["seeds"]
            if [s["seed"] for s in seeds] != list(SEEDS):
                raise ValueError("Unexpected input sensitivity seeds")
            scores = [s["baseline"]["ap_new"] for s in seeds]
            if baseline is not None and scores != baseline:
                raise ValueError("Changed control across input groups")
            baseline = scores
            delta = mean(s["masked"]["ap_new"] - s["baseline"]["ap_new"] for s in seeds)
            close(delta, record["mean_delta"]["ap_new"], feature)
            changes[feature] = delta
        report["models"][name] = dict(ap_new=mean(baseline), delta_ap_new=changes)
    return report


def published_benchmark():
    """Test aggregates are historical evidence. They never enter model selection."""
    data = json.loads(source(BENCHMARK))["ndws"]
    previous = json.loads(source("results/huot_model_comparison/metrics.json"))
    reference = previous["models"][data["team_model"]]["seeds"]
    if data["test_tiles"] != 1689:
        raise ValueError("Unexpected test population")
    for seed, row, ref in zip(SEEDS, data["team_seeds"], reference, strict=True):
        if seed != row["seed"] or seed != ref["seed"]:
            raise ValueError("Unexpected benchmark seeds")
        for area, suffix in (("all", ""), ("new", "_new")):
            if row[area] != ref["test" + suffix]:
                raise ValueError("Archived results disagree")
            close(row[area]["threshold"], ref["val" + suffix]["threshold"], "validation threshold")
    for area in ("all", "new"):
        support = verify_metrics(data["demo"][area])
        if any(verify_metrics(r[area]) != support for r in data["team_seeds"]):
            raise ValueError("Different test supports")
        for k, value in data["team_mean"][area].items():
            close(value, mean(r[area][k] for r in data["team_seeds"]), k)
    return {"source": BENCHMARK, "tiles": data["test_tiles"], "rule": data["threshold_rule"],
            "scope": "previously reported, separate thresholds per population, no new test run",
            "attention_model": data["team_model"], "attention_mean": data["team_mean"],
            "attention_seeds": [{k: r[k] for k in ("seed", "all", "new")} for r in data["team_seeds"]],
            "auxiliary_seed42": {k: data["demo"][k] for k in ("all", "new")}}


def verify_phase6(data, handoff):
    """Check quantization deltas against all 25 verified FP16 validation exports."""
    prev, y, manifest = load_validation(data)
    with (ROOT / "results/phase6a/per_run.csv").open(encoding="utf-8", newline="") as stream:
        reference = {row["run_id"]: row for row in csv.DictReader(stream)}
    mask = y != -1
    errors = []
    for entry in manifest["runs"]:
        name = entry["run_id"]
        p, _ = load_prediction(handoff / "validation_v2", name, manifest, "handoff")
        row = reference[name]
        if row["dataset_fingerprint"] != manifest["dataset_fingerprint"]:
            raise ValueError(f"Dataset mismatch for {name}")
        ap = average_precision(validate(p, y, prev)[mask], y[mask])
        delta = ap - float(row["overall_ap"])
        expected = float(row["float16_delta_ap"])
        close(delta, expected, name)
        errors.append(abs(delta - expected))
    if len(errors) != 25 or len(reference) != 25:
        raise ValueError("Expected 25 exports")
    print(f"Verified 25 FP16 validation AP differences. Maximum discrepancy {max(errors):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-maps", action="store_true", help="Also check local Phase 6A exports")
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--handoff", type=Path, default=ROOT / "handoff")
    parser.add_argument("--out", type=Path, default=ROOT / "results/reliability/study/benchmark.json")
    args = parser.parse_args()
    results = dict(source_revision=REVISION, paired_validation=paired_validation(),
                   input_sensitivity=input_sensitivity(),
                   historical_test=published_benchmark())
    if args.verify_maps:
        verify_phase6(args.data, args.handoff)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Checked six validation runs and four historical benchmark entries. Wrote {args.out.name}")
