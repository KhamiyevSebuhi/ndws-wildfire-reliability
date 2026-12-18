"""Derive static charts from the same validation pixels used by the paper."""

import base64
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.special import expit, logit

from analysis.budget import boundary
from analysis.comparison import audit
from analysis.overlap import separate_pairs, windows_from_pairs
from analysis.refresh import OUT
from analysis.reliability import partition
from analysis.reproduce import BUNDLE, load_bundle

DATA = Path(__file__).resolve().parent / "data"
METRICS = ("ap", "precision", "recall", "f1", "iou")
MODELS = ("NDWS_v1", "trio_A1")
RESERVES = (0, .025, .05, .075, .1, .15, .2)


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def records(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def raw(array, dtype="<f4"):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def gallery(extra, previous, target, scores, held):
    rows = records("study/gallery.csv")
    ids = [int(r["tile_index"]) for r in rows]
    require(len(set(ids)) == 12 and set(ids) <= set(held), "Invalid gallery selection")
    require(extra["ids"].tolist() == ids, "Gallery order changed")
    require(np.array_equal(extra["layers"][:, 11], previous[ids]), "Wrong previous fire masks")
    tiles = []
    threshold = float(rows[0]["threshold"])
    for row, i, x, single in zip(rows, ids, extra["layers"], extra["single"], strict=True):
        event = target[i]
        require(float(row["threshold"]) == threshold, "Mixed gallery thresholds")
        positive = single.astype(float) >= threshold
        counts = [int(((event == y) & (positive == hit)).sum())
                  for y, hit in ((1, True), (0, True), (1, False), (0, False))]
        require(counts == [int(row[k]) for k in ("tp", "fp", "fn", "tn")], f"Tile {i} changed")
        tiles.append(dict(id=i, rank=row["group"], x=raw(x), y=raw(event, "i1"),
                          q=[raw(s[i]) for s in scores] + [raw(single)]))
    return tiles, threshold


def matched_view(extra, previous, target, scores, held, components, edges):
    cases = windows_from_pairs(64, held, components, edges)
    require(len(cases) == 88, "Unexpected matched sample")

    def support(case):
        left, right, changed, _ = case
        keep = changed & (previous[left] == 0) & (previous[right] == 0)
        return int((keep & (target[left] == 1) & (target[right] == 1)).sum())

    a, b, changed, _ = max(cases, key=support)
    require(extra["pair"].tolist() == [a[0], b[0]], "Different paired views")
    require(np.array_equal(target[a], target[b]), "Misaligned matched targets")

    def view(window, elevation):
        i, sy, sx = window
        return [int(i), sy.indices(64)[0], sx.indices(64)[0], raw(elevation),
                raw(target[i], "i1"), *[raw(s[i]) for s in scores]]

    return dict(a=view(a, extra["elevation"][0]), b=view(b, extra["elevation"][1]),
                shape=list(changed.shape), mask=raw(changed, "u1"))


def agreement(paired, models, category):
    """Keep unrounded FP32 pairs. Only the displayed density grid has 40 bins."""
    checks = []
    for level, group in enumerate(("all", "new", "distance/over_5px")):
        mask = category >= level
        require(int(mask.sum()) == (36542, 29504, 14411)[level], "Different fire population")
        hits = []
        for model, vector in zip(models, paired, strict=True):
            flags = vector[mask].astype(float) >= model["assessment"]["threshold"]
            require(flags.sum() == model["strata"][group]["tp"], f"Wrong detections for {group}")
            hits.append(flags)
        counts = np.bincount(hits[0].astype(int) + 2 * hits[1], minlength=4)
        grid = np.histogram2d(paired[0][mask].astype(float), paired[1][mask].astype(float),
                              bins=40, range=((0, 1), (0, 1)))[0]
        require(counts.sum() == grid.sum() == mask.sum(), "Agreement totals differ")
        checks.append(dict(counts=counts.tolist(), grid=raw(grid.T, "<u2")))
    return dict(scores=[raw(p) for p in paired], population=raw(category, "u1"), checks=checks)


def curve(scores, fire):
    """True and false positive counts at each of 1,001 decision cutoffs."""
    thresholds = np.linspace(0., 1., 1001)
    groups = [np.sort(scores[f]) for f in (fire, ~fire)]
    return np.stack([g.size - np.searchsorted(g, thresholds) for g in groups], axis=1).tolist()


def allocate(scores, mask, mass):
    """Share ties at the boundary so expected alerts match the requested budget."""
    require(0 < mass <= mask.sum(), "Insufficient candidates for alert allocation")
    cutoff, _, share = boundary(scores[mask], mass / mask.sum())
    return np.where(mask, np.where(scores > cutoff, 1., np.where(scores == cutoff, share, 0.)), 0.)


def budgets(scores, valid, fire, edge, published):
    output = []
    for portion in (.01, .02):
        total = valid.sum() * portion
        pooled = allocate(scores, valid, total)
        available = pooled[edge].sum()
        for reserve in RESERVES:
            mass = total * reserve
            alerts = pooled
            if available < mass:
                alerts = allocate(scores, edge, mass) + allocate(scores, valid & ~edge, total - mass)
            hits = alerts * fire
            outer = (hits * edge).sum(axis=0)
            require(abs(alerts.sum() - total) < 1e-6, "Alert capacity changed")
            output.append(dict(budget=portion, reserve=reserve, overall=round(hits.sum(), 6),
                               far=round(outer.sum(), 6),
                               locations=[[int(k), round(outer.flat[k], 6)] for k in np.flatnonzero(outer)]))
    for row in published:
        if row["group"] not in ("overall", "location/outside/over_5px"):
            continue
        result = next(r for r in output if (r["budget"], r["reserve"]) == (row["budget"], row["reserve"]))
        key = "overall" if row["group"] == "overall" else "far"
        require(abs(row["tp"] - result[key]) < 1e-5, "Published budget mismatch")
    return output


def chart_series(models, transfer):
    def pack(rows):
        return {k: [float(r[k]) for r in rows] for k in METRICS}

    summary = [r for r in records("study/summary.csv") if r["population"] == "overall"]
    families = []
    for pattern, label in (
        ("persistence", "Persistence"), ("logreg", "Logistic regression"),
        ("logreg_nbr", "Logistic + neighbours"), ("phase4_resnet18_unet_frozen", "ResNet18 · frozen"),
        ("phase4_resnet18_unet_pretrained", "ResNet18 · pretrained"),
        ("phase4_resnet18_unet_scratch", "ResNet18 · scratch"), ("phase4_segformer", "SegFormer-B0"),
        ("a1_shared_lr", "SegFormer · shared LR"), ("phase4_unet", "U-Net"),
    ):
        rows = [r for r in summary if r["run_id"] == pattern]
        if not rows:
            rows = sorted((r for r in summary if pattern in r["run_id"]), key=lambda r: r["run_id"][-2:])
            require([r["run_id"][-2:] for r in rows] == ["42", "43", "44"], f"Bad seeds for {pattern}")
        require(len(rows) in (1, 3), "Unexpected family size")
        families.append(dict(name=label, **pack(rows)))
    for model, label in zip(models, ("Proximity U-Net", "Four-model ensemble"), strict=True):
        row = dict(ap=model["assessment"]["ap"], **model["strata"]["all"])
        families.append(dict(name=label, **pack([row])))

    archive = json.loads((DATA / "benchmarks.json").read_text("utf-8"))
    require(archive["revision"] == transfer["source_commit"], "Wrong transfer revision")
    logged = transfer["full_validation"]
    seeds = logged["paired_seeds"]
    runs = []
    for arm in ("T0", "T2"):
        rows = [r for r in archive["transfer"] if r["arm"] == arm]
        by_seed = {r["seed"]: r for r in rows}
        require(len(rows) == len(by_seed) == len(seeds) == 6, "Expected six matched seeds")
        values = pack([by_seed[s] for s in seeds])
        require(abs(np.mean(values["ap"]) - logged["transfer"]["ap"]["means"][arm]) < 1e-9,
                "Transfer AP mismatch")
        runs.append(values)
    return families, runs, seeds, archive["cost"]


def datasets():
    record = read("comparison.json")
    audit(record)
    inputs = load_bundle(BUNDLE, record["prediction_sha256"])
    edges = inputs["edges"].tolist()
    previous, target = inputs["previous"], inputs["target"]
    scores = [inputs[k] for k in MODELS]
    models = [record["models"][k] for k in MODELS]
    initial, held = partition(len(target))
    fit, components, _ = separate_pairs(len(target), initial, held, edges)
    for name, indices in (("fit", fit), ("assessment", held)):
        digest = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
        require(digest == record["split"][name], f"Wrong {name} tiles")

    with np.load(DATA / "context.npz", allow_pickle=False) as extra:
        tiles, cut = gallery(extra, previous, target, scores, held)
        pair = matched_view(extra, previous, target, scores, held, components, edges)

    valid, fire = target[held] != -1, target[held] == 1
    prev = previous[held]
    distance = np.array([distance_transform_edt(p != 1) if (p == 1).any()
                         else np.full(p.shape, np.inf) for p in prev])
    far = (prev == 0) & np.isfinite(distance) & (distance > 5)
    edge = far & valid
    edge[:, 16:48, 16:48] = False
    require((valid.sum(), fire.sum(), (fire & edge).sum()) == (2504914, 36542, 4725),
            "Different assessment population")
    category = ((prev == 0).astype("u1") + far.astype("u1"))[fire]
    joint = agreement([p[held][fire] for p in scores], models, category)
    for model, values in zip(models, scores, strict=True):
        q = values[held].astype(float)
        metrics = model["assessment"]
        overall = model["strata"]["all"]
        pred = (q >= metrics["threshold"]) & valid
        require((pred & fire).sum() == overall["tp"] and (pred & ~fire).sum() == overall["fp"],
                "Decision counts changed")
        p = q[valid]
        corrected = expit(metrics["slope"] * logit(np.clip(p, 1e-6, 1-1e-6)) + metrics["intercept"])
        for key, vector in (("raw_brier", p), ("scaled_brier", corrected)):
            require(abs(np.mean((vector - fire[valid]) ** 2) - metrics[key]) < 1e-10,
                    f"Different {key}")
        model["curve"] = curve(p, fire[valid])
        model["allocation"] = budgets(q, valid, fire, edge, model["budgets"])

    families, runs, seeds, cost = chart_series(models, read("phase10.json"))
    study = dict(models=models, results=families, transfer=runs, seeds=seeds, cost=cost, pair=pair,
                 diff=record["scaled_brier_trio_minus_v1"], galleryThreshold=cut,
                 terciles=read("study/protocol.json")["terciles"])
    return {"study": study, "joint": joint, "tiles": tiles}
