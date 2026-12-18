"""Compare two frozen NDWS ensembles on identical tiles. No training or test reads."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np

from src.metrics import scores_from_counts
from .fp32 import ap, diagnostics, full_metrics
from .inputs import ROOT, digest, load_validation
from .overlap import separate_pairs, translated_pairs, windows_from_pairs
from .refresh import OUT
from .reliability import calibration, partition, validate

VERSION = "f3de413b80ebcbc4db676b1a05ac6cb8aa04cce5"
PACKAGE = "models/NDWS_Sanan_v1"
VERSION_HASH = "a8fec9adca99652e81da9e8ec1c1e5eb2d2a40df79a01656b53f209fa6328bb0"
DATA = ROOT / "data/processed"


def release():
    def read(name):
        return subprocess.check_output(["git", "show", f"{VERSION}:{PACKAGE}/{name}"], cwd=ROOT)

    sums = {line.split()[1]: line.split()[0] for line in read("SHA256SUMS").decode().splitlines()}
    files = {}
    for key in ("val_pred.npy", "manifest.json", "expected.json"):
        raw = read(key)
        if hashlib.sha256(raw).hexdigest() != sums[key]:
            raise ValueError(f"Checksum mismatch: {key}")
        files[key] = raw
    if sums["val_pred.npy"] != VERSION_HASH:
        raise ValueError("Prediction changed")
    return (np.load(io.BytesIO(files["val_pred.npy"]), allow_pickle=False),
            json.loads(files["manifest.json"]), json.loads(files["expected.json"]))


def check_reference(scores, labels, cutoff, expected):
    """Reproduce per-region selection cuts and seeded top-1% ties from the release."""
    positive = labels == 1
    fire = int(positive.sum())
    hit = scores >= cutoff
    tp = int(positive[hit].sum())
    fp = int(hit.sum()) - tp
    count = max(1, len(scores) // 100)
    order = np.random.default_rng(42).permutation(len(scores))
    boundary = np.partition(scores, -count)[-count]
    above = scores > boundary
    tied = order[scores[order] == boundary][:count - int(above.sum())]
    hits = int(positive[above].sum() + positive[tied].sum())
    result = dict(tp=tp, fp=fp, fn=fire-tp, tn=len(scores)-fire-fp, n_valid=len(scores),
                  threshold=cutoff, pos_rate=fire/len(scores), auc_pr=ap(scores, positive),
                  top1_alerts=count, top1_hits=hits, top1_recall=hits/fire,
                  top1_precision=hits/count, **scores_from_counts(tp, fp, fire-tp))
    for k, v in result.items():
        if not np.isclose(v, expected[k], rtol=0, atol=1e-9):
            raise ValueError(f"Reference mismatch for {k}: {v} vs {expected[k]}")
    return result


def paired_brier(a, b, y, groups):
    """Mean squared error difference (B minus A), resampling linked tiles together."""
    valid = y != -1
    if a.shape != y.shape or b.shape != y.shape or len(groups) != len(y):
        raise ValueError("Misaligned observations")
    component = np.unique(groups, return_inverse=True)[1]
    num = np.bincount(component, weights=np.where(valid, (b-y)**2-(a-y)**2, 0).sum((1, 2)))
    den = np.bincount(component, weights=valid.sum((1, 2)))
    if not den.sum():
        raise ValueError("No observed targets")
    draw = np.random.default_rng(2026).integers(len(den), size=(1000, len(den)))
    n = den[draw].sum(1)
    use = n > 0
    diffs = num[draw].sum(1)[use] / n[use]
    return dict(delta=num.sum()/den.sum(), ci95=np.quantile(diffs, [.025, .975]).tolist(),
                components=len(den), draws=len(diffs))


def original_inputs(ensemble):
    """Collect the observations and input geometry needed for the two-model comparison."""
    from .strata import _medians

    prev, y, dataset = load_validation(DATA)
    pred, meta, expected = release()
    original = json.loads((OUT / "ensemble/validation.json").read_text(encoding="utf-8"))
    if digest(ensemble) != original["sha256"]:
        raise ValueError("Provide the unmodified FP32 four-model array")
    maps = {"NDWS_v1": pred, "trio_A1": np.load(ensemble, allow_pickle=False)}
    for p in maps.values():
        if validate(p, y, prev).shape != p.shape or p.dtype != np.float32:
            raise ValueError("Expected original FP32 maps")
    for name in ("val_x.npy", "val_y.npy"):
        known = dataset["validation_reconstruction_hashes"]["data/processed/" + name]["sha256"]
        if known != meta["validation_sha256"][name]:
            raise ValueError("Different validation data")
    _, held = partition(len(y))
    if not np.array_equal(held, meta["holdout_tiles"]):
        raise ValueError("Incompatible assessment tiles")
    x = np.load(DATA / "val_x.npy", mmap_mode="r")
    prior = json.loads((OUT / "study/protocol.json").read_text(encoding="utf-8"))
    if digest(DATA / "train_x.npy") != prior["train_x_sha256"]:
        raise ValueError("Training inputs changed")
    train = np.load(DATA / "train_x.npy", mmap_mode="r")
    inputs = dict(maps, previous=prev.astype(np.int8), target=y,
                  edges=np.asarray(list(translated_pairs(x)), dtype="<i4"),
                  cuts=np.array([meta["thresholds"]["selection"][k] for k in ("all", "new", "far")]))
    for prefix, data in (("train", train), ("val", x)):
        for key, values in _medians(data, np.arange(len(data))).items():
            inputs[f"{prefix}_{key}"] = values
    return inputs, expected


def evaluate(ensemble):
    return evaluate_maps(*original_inputs(ensemble))


def evaluate_maps(inputs, expected):
    """Fit and score both models. Expected release metrics are only used for checks."""
    from scipy.special import expit
    from src.data import fire_distances
    from .budget import budget_rows
    from .strata import FEATURES, strata_from_medians
    from .study import logits, summarize

    prev, y = inputs["previous"], inputs["target"]
    maps = {k: inputs[k] for k in ("NDWS_v1", "trio_A1")}
    for p in maps.values():
        if validate(p, y, prev).shape != (1877, 64, 64) or p.dtype != np.float32:
            raise ValueError("Invalid validation inputs")
    pred = maps["NDWS_v1"]
    original = json.loads((OUT / "ensemble/validation.json").read_text(encoding="utf-8"))
    prior = json.loads((OUT / "study/protocol.json").read_text(encoding="utf-8"))
    initial, held = partition(len(y))
    edges = inputs["edges"].tolist()
    fit, comp, _ = separate_pairs(len(y), initial, held, edges)
    cuts = dict(zip(("all", "new", "far"), inputs["cuts"], strict=True))
    for key, ix in (("fit", fit), ("assessment", held)):
        if hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest() != prior["index_sha256"][key]:
            raise ValueError("Screened split changed")
    dist = fire_distances(prev)
    new = (prev == 0) & (y != -1)
    regions = {"all": y != -1, "new": new, "far": new & (dist > 5) & np.isfinite(dist)}
    reference = {}
    for part, idx in (("validation", slice(None)), ("holdout", held)):
        reference[part] = {}
        for area, eligible in regions.items():
            mask = eligible[idx]
            reference[part][area] = check_reference(
                pred[idx][mask], y[idx][mask], cuts[area],
                expected[part][area])
        print(part, "all three populations verified", flush=True)

    target, today = y[held], prev[held]
    train = {k: inputs["train_" + k] for k in FEATURES}
    sample = {k: inputs["val_" + k][held] for k in FEATURES}
    masks, _ = strata_from_medians(train, sample, today, target)
    pairs = windows_from_pairs(y.shape[-1], held, comp, edges)
    results = {}
    calibrated = {}
    for name, p in maps.items():
        q = p[held].astype(float)
        stats = diagnostics(p, y, prev, fit, held, masks, pairs)
        threshold = stats["threshold"]
        calibrated[name] = expit(stats["slope"] * logits(q) + stats["intercept"])
        overall = target != -1
        new_mask = new[held]
        slices = {}
        for k, m in {"all": overall, "new": new_mask, **masks}.items():
            area = m if k == "all" else m & new_mask
            if (area & (target == 1)).any():
                slices[k] = summarize(q >= threshold, target, area, comp[held])
        stats["far_ap"] = ap(q[regions["far"][held]], target[regions["far"][held]] == 1)
        raw_bins = calibration(q[overall], target[overall])[1]
        scaled_bins = calibration(calibrated[name][overall], target[overall])[1]
        budgets = [dict(reserve=share, **r) for b in (.01, .02) for share in (0., .1)
                   for r in budget_rows(q, target, today, masks, b, reserve=share)
                   if r["group"] in ("overall", "new_fire", "location/outside/over_5px")]
        results[name] = dict(full=full_metrics(p, y, prev), assessment=stats, strata=slices,
                             raw_bins=raw_bins, scaled_bins=scaled_bins, budgets=budgets,
                             calibration_delta=paired_brier(q, calibrated[name], target, comp[held]))
        print(f"{name} calibration, spatial errors and alert budgets computed", flush=True)
    with (OUT / "fp32.csv").open(encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["model"] == "trio_A1"]
    if len(rows) != 1:
        raise ValueError("Expected exactly one trio_A1 row in fp32.csv")
    old = rows[0]
    for k, v in results["trio_A1"]["assessment"].items():
        # far_ap is computed only here, not in the earlier 17-map export.
        if k != "far_ap" and (not old.get(k) or not np.isclose(v, float(old[k]), atol=1e-8, rtol=0)):
            raise ValueError("FP32 archive mismatch: " + k)
    return dict(scope="Internal NDWS validation only", release=VERSION,
                prediction_sha256={"NDWS_v1": VERSION_HASH, "trio_A1": original["sha256"]},
                fit=len(fit), assessment=len(held), pairs=len(pairs), split=prior["index_sha256"],
                release_metrics=reference, models=results,
                scaled_brier_trio_minus_v1=paired_brier(*calibrated.values(), target, comp[held]))


def audit(record):
    """Cross-check report numbers using the published aggregate records alone."""
    if record["fit"] != 789 or record["assessment"] != 625 or record["pairs"] != 88:
        raise ValueError("Unexpected comparison design")
    for name in ("NDWS_v1", "trio_A1"):
        r = record["models"][name]
        m = r["assessment"]
        for group, n, positives, prefix in (("all", 2504914, 36542, ""),
                                             ("new", 2443112, 29504, "new_")):
            row = r["strata"][group]
            counts = row["tp"], row["fp"], row["fn"]
            if sum(counts) + row["tn"] != n or counts[0] + counts[2] != positives:
                raise ValueError("Confusion counts disagree with study population")
            for k, value in scores_from_counts(*counts).items():
                if not np.isclose(value, m[prefix+"selected_"+k], rtol=0, atol=1e-10):
                    raise ValueError(f"Decision mismatch for {name} {group} {k}")
        for stage in ("raw", "scaled"):
            bins = r[stage + "_bins"]
            ece = sum(abs(b["mean_score"] * b["pixels"] - b["fires"])
                      for b in bins if b["pixels"]) / 2504914
            if (sum(b["pixels"] for b in bins) != 2504914 or sum(b["fires"] for b in bins) != 36542
                    or not np.isclose(ece, m[stage + "_ece"], atol=1e-10, rtol=0)):
                raise ValueError(f"Invalid calibration bins for {name}")
        for b in r["budgets"]:
            if b["group"] == "overall" and abs(b["alerts"] - b["budget"] * 2504914) > 1e-6:
                raise ValueError("Alert capacity changed")
        if abs(m["scaled_brier"] - m["raw_brier"] - r["calibration_delta"]["delta"]) > 1e-10:
            raise ValueError("Calibration change mismatch")


def plot(record, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.25), sharey=True)
    fig.subplots_adjust(left=.105, right=.975, bottom=.17, top=.78, wspace=.13)
    for axis, name, title in zip(axes, ("NDWS_v1", "trio_A1"),
                                ("A   Proximity U-Net ensemble", "B   Four-model ensemble")):
        r = record["models"][name]
        axis.plot([0, 1], [0, 1], ls="--", lw=1, color="#687888", zorder=1)
        for stage, label, color, marker in (("raw", "Raw", "#b74b16", "o"),
                                           ("scaled", "Recalibrated", "#006c72", "s")):
            bins = [b for b in r[stage+"_bins"] if b["pixels"]]
            axis.scatter([b["mean_score"] for b in bins], [b["fire_rate"] for b in bins],
                         s=[9 + 9*np.log10(b["pixels"]) for b in bins], color=color,
                         marker=marker, label=label, edgecolor="white", linewidth=.5, zorder=3)
        axis.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#17324b", pad=27)
        axis.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False,
                    fontsize=9, borderaxespad=0, handletextpad=.15, columnspacing=1)
        axis.set(xlim=(-.025, 1.025), ylim=(-.03, 1.04))
        axis.set_xticks(np.linspace(0, 1, 6))
        axis.set_yticks(np.linspace(0, 1, 6))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(color="#dce3e9", linewidth=.6)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, labelsize=9)
        axis.set_xlabel("Mean predicted probability", fontsize=10)
    axes[0].set_ylabel("Observed fire rate", fontsize=10)
    fig.savefig(destination, dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensemble", type=Path, help="Original trio_A1.npy for a pixel replay")
    parser.add_argument("--out", type=Path, default=OUT / "comparison.json")
    parser.add_argument("--plot", type=Path, help="Save the calibration comparison figure")
    args = parser.parse_args()
    if args.ensemble:
        record = evaluate(args.ensemble)
        audit(record)
        args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        record = json.loads(args.out.read_text(encoding="utf-8"))
        audit(record)
    if args.plot:
        plot(record, args.plot)
    for name, model in record["models"].items():
        m = model["assessment"]
        print(f"{name}: AP {m['ap']:.5f}, new {m['new_ap']:.5f}, far {m['far_ap']:.5f}, "
              f"F1 {m['selected_f1']:.5f}, Brier {m['raw_brier']:.6f} -> {m['scaled_brier']:.6f}")


if __name__ == "__main__":
    main()
