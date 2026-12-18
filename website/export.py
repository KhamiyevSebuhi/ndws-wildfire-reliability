"""Package the official NDWS test figures for a static, offline browser."""

import base64
import json
from pathlib import Path

import numpy as np

from analysis import official_test as src, paper
from analysis.refresh import OUT

DATA = Path(__file__).resolve().parent / "data"
METRICS = ("ap", "precision", "recall", "f1", "iou")
MODELS = (src.UNET, src.TRIO)
RESERVES = (0, .025, .05, .075, .1, .15, .2)


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def raw(array, dtype="<f4"):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def agreement(paired, models, category):
    """Keep unrounded FP32 pairs. Only the displayed density grid has 40 bins."""
    checks = []
    for level, group in enumerate(("all", "new", "distance/over_5px")):
        mask = category >= level
        require(int(mask.sum()) == src.SUPPORT[("overall", "new_fire", "distant_new")[level]][1], "Different fire population")
        hits = []
        for model, vector in zip(models, paired, strict=True):
            flags = vector[mask].astype(float) >= model["assessment"]["threshold"]
            require(flags.sum() == model["strata"][group]["tp"], f"Wrong detections for {group}")
            hits.append(flags)
        counts = np.bincount(hits[0].astype(int) + 2 * hits[1], minlength=4)
        grid = np.histogram2d(paired[0][mask].astype(float), paired[1][mask].astype(float),
                              bins=40, range=((0, 1), (0, 1)))[0]
        require(counts.sum() == grid.sum() == mask.sum(), "Agreement totals differ")
        checks.append(dict(counts=counts.tolist(), grid=raw(grid.T, "<u4")))
    return dict(scores=[raw(p) for p in paired], population=raw(category, "u1"), checks=checks)


def chart_series(evidence):
    rows = evidence["models"]
    seeds = evidence["comparison"]["seeds"]

    def pack(names, mode="screened"):
        group = [rows[name, "overall"] for name in names]
        return {key: [r[key if key == "ap" else f"{mode}_{key}"] for r in group] for key in METRICS}

    control = paper.control()
    results = [dict(name="Persistence", **{k: [control[k]] for k in METRICS})]
    for k, label in (("hist42", "Focal U-Net"), ("density", "Density U-Net"),
                     ("direct", "Direct U-Net"), ("expanded_best", "SegFormer-B0")):
        results.append(dict(name=label, **pack([k])))
    transfer = []
    for arm, label in (("T0", "NDWS only"), ("T2", "FireComp first")):
        keys = [f"{arm}_seed{seed}" for seed in seeds]
        results.append(dict(name=label, **pack(keys)))
        # The paired transfer experiment reports decisions at 0.5.
        transfer.append(pack(keys, "fixed"))
    for k, label in zip(MODELS, ("Proximity U-Net", "Four-model ensemble"), strict=True):
        results.append(dict(name=label, **pack([k])))
    archive = json.loads((DATA / "benchmarks.json").read_bytes())
    require(archive["revision"] == read("phase10.json")["source_commit"], "Wrong speed study")
    return results, transfer, seeds, archive["cost"]


def regions(study, key):
    output = {}
    for group, record in study["coverage"].items():
        if not record["positives"]:
            continue
        m = record["models"][key]
        tp, fp = m["tp"], m["fp"]
        fn = record["positives"] - tp
        stats = dict(pixels=record["pixels"], tp=tp, fp=fp, fn=fn,
                     recall=tp / record["positives"], f1=2*tp / (2*tp + fp + fn))
        for metric in ("recall", "f1"):
            stats[metric + "_lo"], stats[metric + "_hi"] = m[metric + "_ci"]
        output[group] = stats
    return output


def ensemble(e, record, data, i, key):
    m = e["models"][key, "overall"]
    spatial = e["spatial"]
    matched = spatial["matched"]
    hits = matched["models"][key]
    metrics = dict(record["models"][key]["fit"], ap=m["ap"], selected_f1=m["screened_f1"],
                   new_ap=e["models"][key, "new_fire"]["ap"],
                   far_ap=e["models"][key, "distant_new"]["ap"],
                   matched_center_recall=(hits["center_only"]+hits["both"])/matched["positives"],
                   matched_outside_recall=(hits["outer_only"]+hits["both"])/matched["positives"],
                   **{k: m[k] for k in src.ERRORS})
    strata = regions(spatial, key)
    for k, group in (("all", "overall"), ("new", "new_fire")):
        r = e["models"][key, group]
        strata[k] = dict(tp=r["screened_tp"], fp=r["screened_fp"])
    bins = e["calibration"]["models"][key]
    curve = data["curve" + str(i)]
    require(curve.shape == (1001, 2) and (np.diff(curve, axis=0) <= 0).all(), "Bad curve")
    require(curve[500].tolist() == [m["fixed_tp"], m["fixed_fp"]], "Wrong default threshold")
    allocation = json.loads(str(data["budgets" + str(i)]))
    expected = [(q, r) for q in (.01, .02) for r in RESERVES]
    require([(a["budget"], a["reserve"]) for a in allocation] == expected, "Bad reserve grid")
    for a in allocation:
        require(abs(sum(v for _, v in a["locations"])-a["far"]) < 1e-5, "Map count mismatch")
    for r in spatial["budgets"][key]:
        if r["group"] == "new_fire":
            continue
        a = allocation[expected.index((r["budget"], r["reserve"]))]
        require(abs(a["overall" if r["group"] == "overall" else "far"]-r["tp"]) < 1e-5,
                "Mismatch with published budget table")
    return dict(assessment=metrics, strata=strata, raw_bins=bins["raw"]["bins"],
                scaled_bins=bins["scaled"]["bins"], curve=curve.tolist(), allocation=allocation)


def datasets():
    e, record = paper.evidence(), src.load()
    results, transfer, seeds, cost = chart_series(e)
    with np.load(DATA / "context.npz", allow_pickle=False) as data:
        require(str(data["snapshot"]) == src.SNAPSHOT, "Different official test record")
        models = [ensemble(e, record, data, i, key) for i, key in enumerate(MODELS)]
        ids = data["ids"].tolist()
        require(len(set(ids)) == len(ids) == 12 and min(ids) >= 0 and max(ids) < 1689,
                "Invalid test examples")
        joint = agreement(data["paired"], models, data["category"])
        tiles = [dict(id=k, x=raw(x), y=raw(y, "i1"), q=[raw(q) for q in qs])
                 for k, x, y, qs in zip(ids, data["layers"], data["targets"],
                                        data["gallery"].transpose(1, 0, 2, 3), strict=True)]

        def view(window):
            k, row, col = map(int, window)
            j = ids.index(k)
            return [k, row, col, raw(data["layers"][j, 0]), tiles[j]["y"], *tiles[j]["q"]]

        a, b = map(view, data["windows"])
        pair = dict(a=a, b=b, shape=list(data["changed"].shape), mask=raw(data["changed"], "u1"))
    test = dict(tiles=record["protocol"]["tiles"], known=src.SUPPORT["overall"][0],
                fires=src.SUPPORT["overall"][1], distant=src.SUPPORT["distant_new"][1],
                outer=src.SUPPORT["outer_distant_new"][1])
    ci = e["calibration"]["uncertainty"]["comparisons"]["four_minus_proximity"]
    study = dict(models=models, results=results, transfer=transfer, seeds=seeds, cost=cost,
                 pair=pair, test=test, intervals=ci, terciles=e["spatial"]["terciles"])
    return {"study": study, "joint": joint, "tiles": tiles}
