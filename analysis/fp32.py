"""Reproduce the FP32 archive comparison, without extracting or executing ZIP contents."""

import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from src.metrics import best_f1_threshold, scores_from_counts
from .inputs import ROOT, digest, load_validation
from .overlap import matched_counts, matched_windows, separate
from .refresh import OUT, SEEDS, archived
from .reliability import calibration, partition, validate, write_csv

ARCHIVE = "d81c4241ecd0d6f1c51c7977c309f56f111d678f02cb5ca38647c9cc55f5b231"
MEMBERS = ("hist42", "density", "direct", "expanded_best")
ARMS = ("T0", "T2")
# Phase 10 per_run.csv records only these four. Ensemble and FP32 exports add two.
RUN_METRICS = ("ap", "new_ap", "recall_0.01", "f1")
EXPORT_METRICS = (*RUN_METRICS, "precision", "recall")


def read_map(z, name, expected):
    raw = z.read(name)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Hash mismatch for {name}")
    return np.load(io.BytesIO(raw), allow_pickle=False)


def load_package(path, data, dataset):
    if digest(path) != ARCHIVE:
        raise ValueError("Expected the original complete validation ZIP")
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("manifest.json"))
        index = read_map(z, "validation_indices.npy", meta["indices_sha256"])
        if (dataset != meta["dataset_fingerprint"] or index.dtype != np.int64
                or not np.array_equal(index, np.arange(1877))):
            raise ValueError("Different dataset or sample order")
        for name in ("val_x.npy", "val_y.npy", "stats.json"):
            if digest(data / name) != meta["hashes"][name]:
                raise ValueError(f"Local file differs: {name}")
        rows = list(csv.DictReader(z.read("metrics.csv").decode().splitlines()))
        checks = {r["filename"]: r for r in rows}
        if len(checks) != len(rows) or set(checks) != {r["filename"] for r in meta["arrays"]}:
            raise ValueError("Missing, duplicate or unexpected FP32 metric rows")
        entries = {Path(r["filename"]).stem: r for r in meta["arrays"]}
        expected = [*MEMBERS, "trio_A1", *(f"{a}_seed{s}" for s in SEEDS for a in ARMS)]
        if sorted(entries) != sorted(expected) or len(meta["arrays"]) != len(expected):
            raise ValueError("Missing or duplicate predictions")
        maps = {}
        for k in expected:
            row = entries[k]
            filename = row["filename"]
            p = read_map(z, filename, row["sha256"])
            if (p.shape != (1877, 64, 64) or p.dtype != np.float32 or row["thresholded"]
                    or row["calibrated"] or row["dataset_fingerprint"] != dataset):
                raise ValueError(f"Invalid probability export: {filename}")
            if "_seed" in k:
                arm, seed = k.split("_seed")
                run = ("Ubase_" if arm == "T0" else "T2_") + seed
                if (row["seed"] != int(seed) or row["run_id"] != run
                        or row["endpoint"] != "terminal 6552"):
                    raise ValueError("Unmatched transfer endpoint")
            compare(row.get("metrics"), [checks[filename]], context=filename, atol=0.0)
            maps[k] = p
    if not np.array_equal(np.mean([maps[k] for k in MEMBERS], axis=0), maps["trio_A1"]):
        raise ValueError("Four-model mean differs")
    return maps, entries


def ap(scores, fire):
    """Step AP at positive scores with tied observations evaluated jointly."""
    positive, counts = np.unique(scores[fire], return_counts=True)
    if not len(positive):
        raise ValueError("No positive examples")
    predicted = len(scores) - np.searchsorted(np.sort(scores), positive)
    tp = counts[::-1].cumsum()[::-1]
    return float(np.sum(counts * (tp / predicted)) / tp[0])


def full_metrics(p, y, prev):
    valid = y != -1
    scores, fire = p[valid], y[valid] == 1
    sel = scores >= .5
    tp = int((sel & fire).sum())
    stats = scores_from_counts(tp, int(sel.sum()) - tp, int(fire.sum()) - tp)
    # Match Phase 7 rank(): floor the budget, then share any boundary tie.
    n = len(scores) // 100
    hits = 0.0
    if n:
        cut = np.partition(scores, -n)[-n]
        above, tied = scores > cut, scores == cut
        share = (n - int(above.sum())) / int(tied.sum())
        hits = int((above & fire).sum()) + share * int((tied & fire).sum())
    new = valid & (prev == 0)
    stats.update(ap=ap(scores, fire), new_ap=ap(p[new], y[new] == 1),
                 brier=float(np.mean((scores.astype(float) - fire) ** 2)))
    stats["recall_0.01"] = float(hits / fire.sum())
    return stats


def _metric(row, key, context):
    try:
        raw = row[key]
        if isinstance(raw, (bool, np.bool_)):
            raise TypeError
        value = float(raw)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{context}: missing or invalid {key}") from exc
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{context}: invalid {key} ({value})")
    return value


def compare(full, references, *, fields=EXPORT_METRICS, context="FP32", atol=1e-8):
    """Check both sides, including empty CSV cells and non-finite JSON values."""
    if not references:
        raise ValueError(f"{context}: missing reference metrics")
    for i, source in enumerate(references, 1):
        for key in fields:
            actual = _metric(full, key, f"{context} computed")
            expected = _metric(source, key, f"{context} reference {i}")
            if abs(actual - expected) > atol:
                raise ValueError(f"{context}: validation mismatch for {key}: {actual} vs {expected}")


def diagnostics(p, y, prev, fit, held, masks, pairs):
    from scipy.special import expit
    from .budget import budget_rows
    from .spatial import paired_summary
    from .study import fit_scaling, logits

    scores, labels = p[fit], y[fit]
    threshold = best_f1_threshold(scores, labels)[0]
    slope, intercept = fit_scaling(scores, labels)
    q, target, today = p[held].astype(float), y[held], prev[held]
    valid = target != -1
    scaled = expit(slope * logits(q) + intercept)
    row = dict(threshold=threshold, slope=slope, intercept=intercept)
    for prefix, mask in (("", valid), ("new_", valid & (today == 0))):
        values, truth = q[mask], target[mask]
        row[prefix + "ap"] = ap(values, truth == 1)
        for stage, prob in (("raw_", values), ("scaled_", scaled[mask])):
            stats, _ = calibration(prob, truth)
            for metric in ("brier", "ece"):
                row[prefix + stage + metric] = stats[metric]
        for stage, t in (("fixed_", .5), ("selected_", threshold)):
            alert = values >= t
            tp = int(truth[alert].sum())
            stats = scores_from_counts(tp, int(alert.sum()) - tp, int(truth.sum()) - tp)
            for metric, value in stats.items():
                row[prefix + stage + metric] = value
    counts = matched_counts(pairs, prev, y, p, threshold)
    matched = paired_summary(counts.astype(float))
    for key in ("center_recall", "outside_recall", "gap"):
        row["matched_" + key] = matched[key]
    row["gap_lo"], row["gap_hi"] = matched["gap_interval"]
    for pct in (1, 2):
        for r in budget_rows(q, target, today, masks, pct / 100):
            group = {"overall": "all", "new_fire": "new",
                     "location/outside/over_5px": "outer_far"}.get(r["group"])
            if group:
                row[f"{group}_recall_at_{pct}pct"] = r["recall"]
    return row


def run(path, out):
    data = ROOT / "data/processed"
    prev, y, manifest = load_validation(data)
    maps, entries = load_package(path, data, manifest["dataset_fingerprint"])
    refs = {(r["id"], r["policy"]): r for r in archived("per_run")}
    ensembles = {r["group"]: r for r in archived("ensembles")}
    maps["trio"] = np.mean([maps[k] for k in MEMBERS[:3]], axis=0)
    rows = []
    for name, p in maps.items():
        validate(p, y, prev)
        r = entries.get(name)
        full = full_metrics(p, y, prev)
        if name in ("trio", "trio_A1"):
            compare(full, [ensembles.get(name)], context=f"{name} ensembles.csv")
        else:
            policy = "selected" if name in ("hist42", "expanded_best") else "terminal"
            record = refs.get((r["run_id"], policy))
            compare(full, [record], fields=RUN_METRICS, context=f"{name} per_run.csv")
        if r:
            compare(full, [r["metrics"]], context=f"{name} manifest.json")
        rows.append(dict(model=name, **{"full_" + k: v for k, v in full.items()}))
        print(f"{name}: full validation AP {full['ap']:.6f}", flush=True)

    from .spatial import regions
    x = np.load(data / "val_x.npy", mmap_mode="r")
    initial, held = partition(len(y))
    fit, groups, _ = separate(x, initial, held)
    prior = json.loads((OUT / "study/protocol.json").read_text(encoding="utf-8"))
    for key, ix in (("fit", fit), ("assessment", held)):
        if hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest() != prior["index_sha256"][key]:
            raise ValueError("Unexpected split")
    pairs = matched_windows(x, held, groups)
    _, masks = regions(prev[held])
    for row in rows:
        name = row["model"]
        row.update(diagnostics(maps[name], y, prev, fit, held, masks, pairs))
        print(f"{name}: assessment Brier {row['raw_brier']:.6f} -> {row['scaled_brier']:.6f}", flush=True)
    write_csv(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=OUT / "fp32.csv")
    args = parser.parse_args()
    run(args.archive, args.out)
