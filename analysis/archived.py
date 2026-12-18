"""Bound calibration from archived FP32 validation histograms, without raw maps.

Run from the project root with python -m analysis.archived. Only the seed-42
summaries with explicit histogram edges are used. AP and counts at 0.5 are
archived measurements. Interior thresholds use exact histogram tail counts.
These deterministic bounds describe missing within-bin scores. Sampling
uncertainty requires a separate analysis of the original validation maps.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.metrics import scores_from_counts


LABELS = {
    "phase4_unet_focal_fp32_seed42": "U-Net · Focal",
    "phase5d_l1_bce_unweighted_seed42": "U-Net · BCE",
    "phase5d_l2_bce_pos3_seed42": "U-Net · BCE 3:1",
    "phase5d_l3_focal_pos3_seed42": "U-Net · Focal 3:1",
    "phase5d_l4_bce_seed42": "U-Net · BCE ≈90:1",
    "phase4_segformer_focal_fp32_seed42": "SegFormer · scratch",
    "phase5f_a1_shared_lr_seed42": "SegFormer · ImageNet",
    "phase5f_a2_differential_lr_seed42": "SegFormer · two rates",
    "phase4_resnet18_unet_pretrained_focal_fp32_seed42": "ResNet U-Net · ImageNet",
    "phase5h_resnet18_hybrid_unet_seed42": "ResNet U-Net · hybrid",
    "phase5j_resnet18_differential_seed42": "ResNet U-Net · two rates",
    "persistence": "Persistence · binary",
}


def histogram_bounds(edges, negative, positive):
    """Bound mean probability, signed bias, binary ECE and Brier score.

    Let k of n labels in a bin be positive. The bin contributes |sum(p)-k|/N
    to ECE. Its probability sum lies in [n*lo, n*hi]. For Brier, (p-y)^2
    increases with p for negatives and decreases with p for positives.
    """
    edges = np.asarray(edges, dtype=float)
    neg, pos = np.asarray(negative), np.asarray(positive)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or edges[0] < 0 or edges[-1] != 1 or not np.all(np.diff(edges) > 0)):
        raise ValueError("Expected increasing finite bin edges ending at one.")
    for counts in (neg, pos):
        if (counts.shape != (len(edges) - 1,) or counts.dtype.kind not in "iu"
                or np.any(counts < 0)):
            raise ValueError("Expected one nonnegative integer count per bin and class.")
    neg, pos = neg.astype(np.float64), pos.astype(np.float64)
    total = int(neg.sum()) + int(pos.sum())
    if total == 0:
        raise ValueError("No observed targets.")
    # tools/phase5d/analyze.py floors scores at 1e-8 for binning only.
    lo, hi = np.r_[0.0, edges[1:-1]], edges[1:]
    size = neg + pos
    prev = int(pos.sum()) / total
    mean_lo, mean_hi = (size @ lo) / total, (size @ hi) / total
    left, right = size * lo - pos, size * hi - pos
    return {
        "n_valid": total, "n_fire": int(pos.sum()), "prevalence": prev,
        "mean_lo": mean_lo, "mean_hi": mean_hi,
        "bias_lo": mean_lo - prev, "bias_hi": mean_hi - prev,
        "ece_lo": np.maximum(0, np.maximum(left, -right)).sum() / total,
        "ece_hi": np.maximum(abs(left), abs(right)).sum() / total,
        "brier_lo": (neg @ lo**2 + pos @ (1 - hi)**2) / total,
        "brier_hi": (neg @ hi**2 + pos @ (1 - lo)**2) / total,
    }


def operating_points(edges, negative, positive):
    """Exact counts for score >= threshold at 0 and interior FP64 bin edges.

    The top bin includes 1.0, whose individual count is unavailable.
    """
    tp, fp = sum(positive), sum(negative)
    fire, clear = tp, fp
    for threshold, neg, pos in zip([0.0, *edges[1:-1]], negative, positive, strict=True):
        yield {"threshold": threshold, "tp": tp, "fp": fp, "fn": fire - tp, "tn": clear - fp}
        tp -= pos
        fp -= neg


def persistence_bounds(val):
    """Binary p in {0,1} makes ECE and Brier equal the error fraction."""
    n = val["n_valid"]
    fire = val["tp"] + val["fn"]
    mean = (val["tp"] + val["fp"]) / n
    error = (val["fp"] + val["fn"]) / n
    result = {"n_valid": n, "n_fire": fire, "prevalence": fire / n}
    for name, value in (("mean", mean), ("bias", mean - fire / n), ("ece", error), ("brier", error)):
        result[name + "_lo"] = result[name + "_hi"] = value
    return result


def collect(root):
    """Keep one copy of the shared ResNet control after a consistency check."""
    bounds, points, seen = [], [], {}
    baseline = json.loads((root / "runs/persistence/metrics.json").read_text(encoding="utf-8"))["val"]
    n, fire = baseline["n_valid"], baseline["tp"] + baseline["fn"]

    def add(run_id, source, val, estimates, curve):
        if (val["threshold"] != 0.5 or not 0 <= val["auc_pr"] <= 1
                or val["n_valid"] != n or estimates["n_valid"] != n or estimates["n_fire"] != fire
                or val["tp"] + val["fn"] != fire or val["tn"] + val["fp"] != n - fire):
            raise ValueError(f"Inconsistent validation metrics for {run_id}")
        bounds.append({"run_id": run_id, "model": LABELS[run_id], "source": source,
                       "seed": "" if run_id == "persistence" else 42, "ap": val["auc_pr"], **estimates})
        curve.append({k: val[k] for k in ("threshold", "tp", "fp", "fn", "tn")})
        previous = (fire, n - fire)
        for row in sorted(curve, key=lambda x: x["threshold"]):
            if not (0 <= row["tp"] <= previous[0] and 0 <= row["fp"] <= previous[1]):
                raise ValueError(f"Inconsistent threshold counts for {run_id}")
            previous = row["tp"], row["fp"]
            scores = scores_from_counts(row["tp"], row["fp"], row["fn"])
            points.append({"run_id": run_id, **row, **scores})

    for phase in ("phase5d", "phase5f", "phase5h", "phase5j"):
        data = json.loads((root / "results" / phase / "summary.json").read_text(encoding="utf-8"))
        edges = data["score_histogram_edges" if phase == "phase5d" else "histogram_edges"]
        if len(edges) != 65 or not np.allclose(edges, np.geomspace(1e-8, 1, 65), rtol=1e-12, atol=0):
            raise ValueError(f"Unexpected score bins in {phase}")
        for run in data["runs"]:
            name, val, hist = run["run_id"], run["overall"], run["score_distributions"]
            identity = (edges, hist, val, run["config_sha256"])
            if name in seen:
                if seen[name] != identity:
                    raise ValueError(f"Conflicting copies of {name}")
                continue
            seen[name] = identity
            neg, pos = (hist[k]["histogram_counts"] for k in ("negative", "positive"))
            estimates = histogram_bounds(edges, neg, pos)
            if sum(neg) != hist["negative"]["count"] or sum(pos) != hist["positive"]["count"]:
                raise ValueError(f"Histogram totals disagree for {name}")
            add(name, phase, val, estimates, list(operating_points(edges, neg, pos)))
    if set(seen) != set(LABELS) - {"persistence"}:
        raise ValueError("Incomplete seed-42 validation inventory.")
    add("persistence", "runs/persistence", baseline, persistence_bounds(baseline), [])
    return bounds, points


def plot_bounds(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    ink, blue, orange = "#19324A", "#067A7B", "#B34C21"
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.7), sharey=True)
    fig.subplots_adjust(left=.245, right=.97, top=.78, bottom=.17, wspace=.21)
    fig.text(.05, .92, "Wildfire probability calibration", fontsize=20, weight="bold", color=ink)
    rate = rows[0]["prevalence"]
    fig.text(.05, .86, f"NDWS validation  ·  FP32 models, seed 42  ·  {rows[0]['n_valid']:,} observed pixels"
             f"  ·  {rate:.2%} fire prevalence", fontsize=11, color=ink)
    axes[0].set_yticks(range(len(rows)), [r["model"] for r in rows])
    axes[0].set_ylim(len(rows) - .5, -.5)
    axes[0].axvline(100 * rate, color=orange, ls="--", lw=1.4)
    for ax, key, title in zip(axes, ("mean", "ece", "brier"),
                              ("Mean score (%)", "ECE (percentage points)", "Brier score")):
        factor = 1 if key == "brier" else 100
        for i, row in enumerate(rows):
            lo, hi = row[key + "_lo"] * factor, row[key + "_hi"] * factor
            if row["run_id"] == "persistence":
                ax.scatter(lo, i, color=ink, s=34, zorder=3)
            else:
                ax.plot([lo, hi], [i, i], lw=3, marker="|", ms=9, mew=1.5, color=blue)
        ax.set_title(title, loc="left", color=ink, fontsize=11, weight="bold", pad=10)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_axisbelow(True)
        ax.grid(color="#DFE7EC", linewidth=.7)
        ax.tick_params(length=0, pad=8, labelcolor=ink)
        ax.spines[:].set_visible(False)
    fig.text(.05, .075, "Lines bound scores within 64 logarithmic bins. Dots show exact persistence values."
             " The dashed line marks fire prevalence.", fontsize=10, color=ink)
    fig.text(.05, .035, "The bounds reflect unavailable within-bin probabilities."
             " No sampling confidence intervals were estimated.", fontsize=10, color=ink)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/reliability/archived"))
    out = parser.parse_args(argv).out
    bounds, points = collect(Path(__file__).resolve().parents[1])
    out.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("bounds.csv", bounds), ("operating_points.csv", points)):
        with (out / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    plot_bounds(bounds, out / "bounds.png")
    print(f"Validation only. Wrote {len(bounds)} rows and {len(points)} operating points to {out}.")


if __name__ == "__main__":
    main()
