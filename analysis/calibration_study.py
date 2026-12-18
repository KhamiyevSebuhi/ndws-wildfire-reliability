"""Frozen probability and alert diagnostics. Test labels never select parameters."""

import argparse
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from src.metrics import scores_from_counts
from . import official_test as source
from .inputs import checked_array, digest
from .overlap import translated_pairs
from .refresh import OUT
from .reliability import calibration, validate
from .reproduce import check_record

MODELS = (source.UNET, source.TRIO)
AREAS = ("overall", "new_fire")
STAGES = ("raw", "scaled")
POLICIES = ("fixed", "screened")
BINS = 15
DRAWS, SEED = 10000, 2026
JSON = OUT / "calibration_study.json"
PDF = OUT / "calibration_study.pdf"
require = source.require


def connected(x, edges=None):
    """Join tiles sharing exact translated input patches of at least half a tile."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    pairs = translated_pairs(x) if edges is None else edges
    edges = [(i, j) for i, j, *_ in pairs]
    a, b = zip(*edges) if edges else ([], [])
    graph = coo_matrix((np.ones(len(edges)), (a, b)), shape=(len(x), len(x)))
    n, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    info = dict(tiles=len(x), pairs=len(edges), components=int(n), largest=int(sizes.max()),
                singletons=int((sizes == 1).sum()))
    return labels, info


def inputs(root, record, geometry=connected):
    """Read only the two existing maps and the matching official test inputs."""
    path = root / "official_test/trio_A1.zip"
    require(digest(path) == source.FILES["official_test/trio_A1.zip"], "Test archive mismatch")
    with zipfile.ZipFile(path) as z:
        def array(name, sha):
            data = z.read(name)
            require(hashlib.sha256(data).hexdigest() == sha, f"{name}: wrong split or order")
            return np.load(io.BytesIO(data), allow_pickle=False)

        x = array("test_x.npy", record["test_sha256"]["x"])
        require(x.shape == (1689, 12, 64, 64) and x.dtype == np.float32, "Unexpected inputs")
        labels, info = geometry(x)
        prev = x[:, 11].copy()
        del x
        y = array("test_y.npy", record["test_sha256"]["y"])
        maps = {source.TRIO: array("trio_A1.npy", record["models"][source.TRIO]["prediction_sha256"])}
    maps[source.UNET] = checked_array(root / "NDWS_Sanan_v1/output/test_infer.npy",
                                      record["models"][source.UNET]["prediction_sha256"])
    require(y.shape == (1689, 64, 64) and y.dtype == np.int8, "Unexpected labels")
    for p in maps.values():
        require(p.shape == y.shape and p.dtype == np.float32, "Expected original FP32 maps")
        validate(p, y, prev)
    return maps, y, prev, labels, info


def transform(values, fit):
    from scipy.special import expit
    from .study import logits

    require(fit["slope"] > 0 and math.isfinite(fit["slope"]) and math.isfinite(fit["intercept"]),
            "Expected a finite increasing calibration map")
    return expit(fit["slope"] * logits(np.asarray(values, dtype=float)) + fit["intercept"])


def curves(scores, fire, cut):
    """Step AP uses all distinct positive scores. Store only display counts, never optimize."""
    positives, mass = np.unique(scores[fire], return_counts=True)
    require(0 < len(positives) and int(mass.sum()) < len(scores), "Both labels are required")
    ordered = np.sort(scores)
    tp = np.cumsum(mass[::-1])
    alerted = scores.size - np.searchsorted(ordered, positives[::-1], side="left")
    ap = float(np.sum((tp / alerted) * mass[::-1]) / tp[-1])
    # First attainable recall at or above each grid point. Keep whole tied groups.
    idx = np.unique(np.searchsorted(tp, np.linspace(0, tp[-1], 501)))
    pr = np.column_stack((tp[idx], alerted[idx] - tp[idx])).tolist()
    cuts = np.unique(np.r_[np.linspace(0., 1., 401), cut, .5])
    count = scores.size - np.searchsorted(ordered, cuts, side="left")
    hits = np.r_[tp[::-1], 0][np.searchsorted(positives, cuts, side="left")]
    sweep = [[float(t), int(h), int(n-h)] for t, h, n in zip(cuts, hits, count)]
    return ap, pr, sweep


def probability(scores, y, fit):
    """Keep independent reliability bins and the calibrated mean in each original raw band."""
    scaled = transform(scores, fit)
    report = {}
    for stage, s in zip(STAGES, (scores, scaled)):
        stats, bins = calibration(s, y, BINS)
        # Keep counts and empty bins intact, and export NumPy scalars as native numbers.
        bins = [{k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()}
                for row in bins]
        report[stage] = dict(brier=float(stats["brier"]), ece=float(stats["ece"]),
                             mean=float(stats["mean_score"]), bins=bins)
    index = np.searchsorted(np.linspace(0, 1, BINS+1)[1:-1], scores, side="right")
    sums = np.bincount(index, weights=scaled, minlength=BINS)
    for row, total in zip(report["raw"]["bins"], sums):
        row["scaled_mean_same_pixels"] = float(total / row["pixels"]) if row["pixels"] else None
    threshold = fit["threshold"]
    mapped = float(transform(threshold, fit))
    require(np.array_equal(scores >= threshold, scaled >= mapped), "Changed equivalent decisions")
    return report, mapped, scaled


def decision(tp, fp, positives, n):
    fn = positives - tp
    return dict(tp=tp, fp=fp, fn=fn, tn=n-positives-fp, alerts=tp+fp,
                **scores_from_counts(tp, fp, fn))


def evaluate(p, y, mask, fit, clusters):
    scores, obs = p[mask].astype(float), y[mask]
    fire = obs == 1
    n, pos = len(obs), int(fire.sum())
    report, mapped, scaled = probability(scores, obs, fit)
    cut = fit["threshold"]
    ap, pr, sweep = curves(scores, fire, cut)
    # Sufficient statistics for the same cluster draws across all models and policies.
    counts = np.bincount(clusters, weights=mask.sum(axis=(1, 2)))
    tile = np.repeat(np.arange(len(y)), mask.sum(axis=(1, 2)))

    def total(v):
        by_tile = np.bincount(tile, weights=v, minlength=len(y))
        return np.bincount(clusters, weights=by_tile, minlength=len(counts))

    columns = [counts, total(fire), total((scaled-obs)**2 - (scores-obs)**2),
               total((scaled-obs)**2)]
    decisions = {}
    for policy, t in zip(POLICIES, (.5, cut)):
        alert = scores >= t
        tp, fp = int(np.count_nonzero(alert & fire)), int(np.count_nonzero(alert & ~fire))
        decisions[policy] = dict(threshold=t, **decision(tp, fp, pos, n))
        columns.extend((total(alert & fire), total(alert)))
    report.update(n=n, positives=pos, ap=ap, pr=pr, sweep=sweep,
                  decisions=decisions, mapped_cut=mapped)
    return report, np.column_stack(columns)


def differences(totals):
    n, pos, brier_delta, scaled, tp0, alerts0, tp1, alerts1 = totals.T
    return {
        "brier_change": brier_delta / n, "scaled_brier": scaled / n,
        "recall_change": (tp1 - tp0) / pos,
        "f1_change": 2*tp1/(pos+alerts1) - 2*tp0/(pos+alerts0),
        "screened_f1": 2*tp1/(pos+alerts1),
    }


def paired_intervals(tables, draws=DRAWS, seed=SEED):
    """Percentile intervals for pooled ratios. Draw entire linked groups with replacement."""
    n = len(tables[MODELS[0]])
    require(n > 1 and all(t.shape == (n, 8) for t in tables.values()), "Misaligned components")
    a, b = (tables[k] for k in MODELS)
    require(np.array_equal(a[:, :2], b[:, :2]), "Different target support")
    rng = np.random.default_rng(seed)
    batches = []
    for start in range(0, draws, 128):
        m = min(draws-start, 128)
        sample = rng.integers(n, size=(m, n))
        freq = np.bincount((sample + n*np.arange(m)[:, None]).ravel(), minlength=m*n)
        batches.append(freq.reshape(m, n).astype(float) @ np.column_stack((a, b)))
    total = np.vstack(batches)
    valid = (total[:, 0] > 0) & (total[:, 1] > 0)
    require(valid.any(), "No positive bootstrap support")
    series = {}
    for name, cols in zip(MODELS, np.hsplit(total[valid], 2)):
        point = tables[name].sum(axis=0, keepdims=True)
        series[name] = differences(np.vstack((point, cols)))
    series["four_minus_proximity"] = {
        key: series[MODELS[1]][key] - series[MODELS[0]][key]
        for key in ("scaled_brier", "screened_f1")
    }
    def interval(x):
        lo, hi = np.quantile(x[1:], [.025, .975])
        return dict(estimate=float(x[0]), lo=float(lo), hi=float(hi))

    return dict(valid_draws=int(valid.sum()), comparisons={
        name: {k: interval(v) for k, v in values.items()} for name, values in series.items()
    })


def build(root=source.HANDOFF):
    snapshot = source.load()
    maps, y, prev, labels, info = inputs(root, snapshot)
    results = {}
    for area in AREAS:
        mask = y != -1
        if area == "new_fire":
            mask &= prev == 0
        models, tables = {}, {}
        for name in MODELS:
            fit = snapshot["models"][name]["fit"]
            models[name], tables[name] = evaluate(maps[name], y, mask, fit, labels)
        results[area] = dict(models=models, uncertainty=paired_intervals(tables))
    return dict(snapshot=source.SNAPSHOT, split="NDWS official test", fit_tiles=789,
                bins=BINS, draws=DRAWS, seed=SEED, overlap=info, areas=results)


SNAPSHOT = "46cf47c267362b7f90ca3fc3b0c48bf25f78691c71f9113b195a4991e3aa1a69"


def audit_bins(summary, n, pos):
    bins = summary["bins"]
    require(len(bins) == BINS and sum(b["pixels"] for b in bins) == n
            and sum(b["fires"] for b in bins) == pos, "Incorrect bin support")
    error, total = 0., 0.
    for i, b in enumerate(bins):
        count, hits = b["pixels"], b["fires"]
        require(0 <= hits <= count, "Invalid fire count")
        source.equal(b["lower"], i/BINS, "lower edge")
        source.equal(b["upper"], (i+1)/BINS, "upper edge")
        if not count:
            require(b["mean_score"] is None and b["fire_rate"] is None, "Invented empty bin")
            continue
        require(b["lower"] <= b["mean_score"] <= b["upper"], "Score outside bin")
        source.equal(b["fire_rate"], hits/count, "bin rate")
        total += count*b["mean_score"]
        error += abs(count*b["mean_score"] - hits)
    source.equal(summary["mean"], total/n, "mean score")
    source.equal(summary["ece"], error/n, "ECE")


def audit(data):
    snapshot = source.load()
    rows = source.metrics(snapshot)
    require(data["snapshot"] == source.SNAPSHOT and data["split"] == "NDWS official test"
            and data["fit_tiles"] == 789 and data["bins"] == BINS, "Protocol mismatch")
    require(set(data["areas"]) == set(AREAS), "Missing evaluation population")
    for area, result in data["areas"].items():
        n, pos = source.SUPPORT[area]
        require(set(result["models"]) == set(MODELS), "Missing ensemble")
        require(result["uncertainty"]["valid_draws"] == DRAWS, "Incomplete paired bootstrap")
        for name, stats in result["models"].items():
            ref = rows[name, area]
            require((stats["n"], stats["positives"]) == (n, pos), "Population mismatch")
            source.equal(stats["ap"], ref["ap"], "AP")
            for stage in STAGES:
                audit_bins(stats[stage], n, pos)
                for k in ("brier", "ece"):
                    source.equal(stats[stage][k], ref[stage+"_"+k], k)
            weighted = sum(b["scaled_mean_same_pixels"]*b["pixels"]
                           for b in stats["raw"]["bins"] if b["pixels"])
            source.equal(weighted/n, stats["scaled"]["mean"], "Rebinned calibration")
            tp, fp = 0, 0
            for h, f in stats["pr"]:
                require(tp < h <= pos and fp <= f <= n-pos, "Invalid PR counts")
                tp, fp = h, f
            require(tp == pos, "PR curve does not reach full recall")
            previous = -1.
            tp, fp = pos, n-pos
            for t, h, f in stats["sweep"]:
                require(previous < t <= 1 and 0 <= h <= tp and 0 <= f <= fp, "Invalid threshold curve")
                previous, tp, fp = t, h, f
            for policy in POLICIES:
                r = stats["decisions"][policy]
                for field in ("threshold","tp","fp","fn","tn","precision","recall","f1","iou"):
                    source.equal(r[field], ref[f"{policy}_{field}"], f"{policy}/{field}")
                require(r["alerts"] == r["tp"]+r["fp"], "Incorrect alert count")
                require([r["threshold"], r["tp"], r["fp"]] in stats["sweep"], "Missing locked cut")
            ci = result["uncertainty"]["comparisons"][name]
            for key, diff in {
                "brier_change": ref["scaled_brier"]-ref["raw_brier"],
                "recall_change": ref["screened_recall"]-ref["fixed_recall"],
                "f1_change": ref["screened_f1"]-ref["fixed_f1"],
            }.items():
                source.equal(ci[key]["estimate"], diff, key)
        for metrics in result["uncertainty"]["comparisons"].values():
            for ci in metrics.values():
                require(-1 <= ci["lo"] <= ci["hi"] <= 1, "Invalid interval")


def load(path=JSON):
    result = json.loads(path.read_bytes())
    audit(result)
    require(source.fingerprint(result) == SNAPSHOT, "Calibration study fingerprint mismatch")
    return result


def output_text(data):
    """Keep each operating point on one line in a reviewable JSON export."""
    import re

    text = json.dumps(data, indent=2, allow_nan=False)
    return re.sub(r"\[\s*[-+.0-9eE,\s]+\]", lambda m: json.dumps(json.loads(m[0])), text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Recompute from private, frozen maps")
    parser.add_argument("--handoff", type=Path, default=source.HANDOFF)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--write", type=Path, metavar="DIR", help="Export aggregate JSON and PDF")
    target.add_argument("--check-pdf", action="store_true", help="Reproduce the vector PDF")
    args = parser.parse_args()
    if args.replay:
        recalculated = build(args.handoff)
        audit(recalculated)
        if JSON.exists():
            result = load()
            count = check_record(recalculated, result, "calibration study")
            print(f"Verified {count:,} numeric fields against the two saved FP32 maps.")
        else:
            require(source.fingerprint(recalculated) == SNAPSHOT, "Rebuild differs from reference")
            result = recalculated
    else:
        result = load()
    if args.write or args.check_pdf:
        from .calibration_figures import render
        pdf = render(result)
        if args.write:
            args.write.mkdir(parents=True, exist_ok=True)
            (args.write / JSON.name).write_text(output_text(result), encoding="utf-8", newline="\n")
            (args.write / PDF.name).write_bytes(pdf)
        else:
            require(pdf == PDF.read_bytes(), "Different rendering. Check plotting dependencies.")
    for name, m in result["areas"]["overall"]["models"].items():
        cuts = m["decisions"]
        print(f"{name} | Brier {m['raw']['brier']:.6f} -> {m['scaled']['brier']:.6f} | "
              f"F1 {cuts['fixed']['f1']:.5f} -> {cuts['screened']['f1']:.5f}")
    print("Verified NDWS test diagnostics. Calibration and thresholds are frozen.")


if __name__ == "__main__":
    main()
