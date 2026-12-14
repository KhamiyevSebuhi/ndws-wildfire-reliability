"""Validation sensitivity study with translated-overlap controls and score calibration."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from src.metrics import average_precision, best_f1_threshold, scores_from_counts
from .figures import plot_study
from .gallery import RUN, make_gallery
from .inputs import BASELINES, digest, load_prediction, load_validation
from .overlap import grouped_folds, separate, translated_pairs
from .reliability import N_BINS, SEED, calibration, partition, validate, write_csv
from .strata import make_strata

DRAWS = 1000
FOCAL = {f"phase4_unet_focal_fp32_seed{s}" for s in (42, 43, 44)}


def logits(scores):
    return logit(np.clip(scores.astype(np.float64), 1e-6, 1 - 1e-6))


def fit_scaling(p, y):
    """Fit one increasing logit transform by pixel log loss on observed fit labels."""
    observed = y != -1
    # Aggregate equal scores before optimization. No subsampling or class weights.
    q, inverse, counts = np.unique(p[observed], return_inverse=True, return_counts=True)
    hits = np.bincount(inverse, weights=y[observed])
    n = counts.sum()
    if not 0 < hits.sum() < n or len(q) < 2:
        raise ValueError("Need both labels and at least two different scores")
    x = logits(q)

    def objective(params):
        z = params[0] * x + params[1]
        error = counts * expit(z) - hits
        loss = np.sum(counts * np.logaddexp(0., z) - hits * z) / n
        return loss, np.array([np.sum(error * x), error.sum()]) / n

    result = minimize(objective, [1., 0.], jac=True, method="L-BFGS-B",
                      bounds=[(1e-6, None), (None, None)], options={"gtol": 1e-10, "ftol": 1e-14})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"Calibration failed: {result.message}")
    return tuple(map(float, result.x))


def summarize(alert, target, mask, groups):
    """Micro counts and percentile intervals, resampling whole connected components."""
    index = np.unique(groups, return_inverse=True)[1]

    def totals(condition):
        per_tile = np.count_nonzero(mask & condition, axis=(1, 2))
        return np.bincount(index, weights=per_tile).astype(np.int64)

    counts = np.stack([totals(alert & (target == 1)), totals(alert & (target == 0)),
                       totals(~alert & (target == 1))], axis=1)
    tp, fp, fn = map(int, counts.sum(axis=0))
    draws = np.random.default_rng(SEED).integers(len(counts), size=(DRAWS, len(counts)))
    a, b, c = counts[draws].sum(axis=1).T
    # A resample with no positive support cannot estimate recall.
    ok = a + c > 0
    if not np.any(ok):
        raise ValueError("No fire support for interval")
    r = a[ok] / (a[ok] + c[ok])
    f = 2 * a[ok] / (2 * a[ok] + b[ok] + c[ok])
    lo, hi = np.quantile([r, f], [.025, .975], axis=1)
    pixels = int(mask.sum())
    return dict(pixels=pixels, tiles=int(mask.any(axis=(1, 2)).sum()),
                tp=tp, fp=fp, fn=fn, tn=pixels-tp-fp-fn, **scores_from_counts(tp, fp, fn),
                recall_lo=lo[0], recall_hi=hi[0], f1_lo=lo[1], f1_hi=hi[1],
                bootstrap_valid=int(ok.sum()))


def operating_point(scores, labels, threshold):
    selected = scores >= threshold
    tp = int(np.count_nonzero(selected & (labels == 1)))
    stats = scores_from_counts(tp, int(selected.sum()) - tp, int(labels.sum()) - tp)
    return stats["f1"], stats["recall"], int(selected.sum()) - tp


def support(y):
    return dict(tiles=len(y), observed=int((y != -1).sum()), fires=int((y == 1).sum()))


def check_sensitivity(p, y, initial, assess, components, populations):
    """Secondary comparison. Each fit excludes all 625 assessment indices."""
    score = p[assess].astype(np.float64)
    alert = np.zeros(score.shape, dtype=bool)
    scaled = np.empty_like(score)
    folds = []
    for fit, held in grouped_folds(initial, assess, components, SEED):
        threshold = best_f1_threshold(p[fit], y[fit])[0]
        slope, intercept = fit_scaling(p[fit], y[fit])
        folds.append(dict(fit=support(y[fit]), assessed=int(held.sum()),
                          threshold=threshold, slope=slope, intercept=intercept))
        alert[held] = score[held] >= threshold
        scaled[held] = expit(slope * logits(score[held]) + intercept)
    result = {"folds": folds}
    target = y[assess]
    for area, mask in populations.items():
        stats, _ = calibration(scaled[mask], target[mask])
        f1, recall, fp = operating_point(alert[mask], target[mask], .5)
        result[area] = dict(f1=f1, recall=recall, fp=fp, **stats)
    return result


def study(data, handoff, out):
    previous, y, manifest = load_validation(data)
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    if meta.get("dataset_fingerprint_sha256") != manifest["dataset_fingerprint"] or meta.get("subset"):
        raise ValueError("Expected the full matching NDWS train/validation conversion")
    x = np.load(data / "val_x.npy", mmap_mode="r")
    train = np.load(data / "train_x.npy", mmap_mode="r")
    if len(train) != meta["splits"]["train"]["n"]:
        raise ValueError("Incomplete training inputs")
    initial, assess = partition(len(y))
    fit, components, overlap = separate(x, initial, assess)
    groups = components[assess]
    overlap["train_val_pairs"] = sum(1 for _ in translated_pairs(x, train))
    print(overlap, flush=True)
    target, prev = y[assess], previous[assess]
    masks, cuts = make_strata(data, assess, prev, target)
    for zone in ("center", "outside"):
        for band in ("adjacent", "to_5px", "over_5px"):
            masks[f"location/{zone}/{band}"] = masks[f"location/{zone}"] & masks[f"distance/{band}"]
    valid = target != -1
    populations = {"overall": valid, "new_fire": valid & (prev == 0)}
    record = dict(scope="internal validation only", dataset=manifest["dataset_fingerprint"],
                  train_x_sha256=digest(data / "train_x.npy"), split_seed=SEED,
                  index_sha256={k: hashlib.sha256(a.astype("<i8").tobytes()).hexdigest()
                                for k, a in [("fit", fit), ("assessment", assess)]},
                  overlap=overlap, terciles=cuts, equal_width_bins=N_BINS,
                  support={"initial": support(y[initial]), "retained": support(y[fit]),
                           "assessment": support(target)},
                  component_bootstrap={"draws": DRAWS, "seed": SEED}, runs={})
    summary, slices = [], []
    names = list(BASELINES) + [run["run_id"] for run in manifest["runs"]]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate run IDs")
    for name in names:
        baseline = name in BASELINES
        directory = handoff / ("baselines" if baseline else "validation_v2")
        p, sha = load_prediction(directory, name, manifest, "baseline" if baseline else "handoff")
        p = validate(p, y, previous)
        rec = record["runs"][name] = dict(sha256=sha, dtype=p.dtype.name)
        original = threshold = 0.5
        if name != "persistence":
            original = best_f1_threshold(p[initial], y[initial])[0]
            threshold = best_f1_threshold(p[fit], y[fit])[0]
        q = p[assess].astype(np.float64)
        alert = q >= threshold
        if not baseline:
            slope, intercept = fit_scaling(p[fit], y[fit])
            rec.update(slope=slope, intercept=intercept)
            scaled = expit(slope * logits(q) + intercept)
        if name in FOCAL:
            rec["sensitivity"] = check_sensitivity(p, y, initial, assess, components, populations)
        for area, mask in populations.items():
            scores, labels = q[mask], target[mask]
            stats, bins = calibration(scores, labels)
            adjusted = {"ece": None, "brier": None, "mean_score": None}
            if not baseline:
                adjusted, scaled_bins = calibration(scaled[mask], labels)
                if name in FOCAL and area == "overall":
                    rec.update(raw_bins=bins, scaled_bins=scaled_bins)
            fixed_f1, fixed_r, fixed_fp = operating_point(scores, labels, .5)
            old_f1, old_r, old_fp = operating_point(scores, labels, original)
            summary.append(dict(run_id=name, population=area, threshold=threshold,
                                **summarize(alert, target, mask, groups),
                                ap=average_precision(scores, labels), **stats,
                                scaled_ece=adjusted["ece"], scaled_brier=adjusted["brier"],
                                scaled_mean=adjusted["mean_score"],
                                fixed_f1=fixed_f1, fixed_recall=fixed_r, fixed_fp=fixed_fp,
                                initial_threshold=original, initial_f1=old_f1,
                                initial_recall=old_r, initial_fp=old_fp))
            if name in FOCAL or name == "logreg_nbr":
                for key, subset in masks.items():
                    if area == "overall" and key.startswith(("location/", "distance/")):
                        continue
                    selected = mask & subset
                    if not selected.any():
                        continue
                    slices.append(dict(run_id=name, population=area, group=key, threshold=threshold,
                                       **summarize(alert, target, selected, groups)))
        print(f"{name} threshold {threshold:.6f}", flush=True)
        if name == RUN:
            gallery_scores, gallery_threshold = p, threshold
    out.mkdir(parents=True, exist_ok=True)
    make_gallery(out, previous, y, gallery_scores, assess, gallery_threshold)
    row = next(r for r in summary if r["run_id"] == RUN and r["population"] == "overall")
    plot_study(out, record["runs"][RUN], gallery_scores[assess][valid].astype(float),
               target[valid], row)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "strata.csv", slices)
    (out / "protocol.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--handoff", type=Path, default=Path("handoff"))
    parser.add_argument("--out", type=Path, default=Path("results/reliability/study"))
    args = parser.parse_args()
    study(args.data, args.handoff, args.out)
