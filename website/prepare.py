"""Recreate the small public chart inputs from the verified official test handoff."""

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from analysis import official_test as src, spatial_study as spatial
from analysis.inputs import ROOT
from analysis.budget import boundary
from .export import DATA, MODELS, RESERVES, require, read


def curve(scores, fire):
    """True and false positive counts at each of 1,001 decision cutoffs."""
    thresholds = np.arange(1001, dtype=float) / 1000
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



def illustrations(root):
    """Keep test examples and sufficient statistics, never the complete maps."""
    record = src.load()
    study = spatial.load()
    # Include both defence examples and the two translated views from slide 15.
    ids = np.array([291, 620, 327, 315, 1381, 896, 1657, 1647, 276, 948, 138, 444], dtype="<i4")
    data = dict(ids=ids, snapshot=np.array(src.SNAPSHOT))

    def geometry(x):
        data["layers"] = x[ids]
        return spatial.geometry(x)

    maps, target, prev, _, (_, pairs, _) = spatial.cs.inputs(root / "handoff", record, geometry)
    masks = src._spatial_masks(prev, target)
    far = masks["distance/over_5px"]
    outer = far & masks["location/outside"]
    valid, fire = target != -1, target == 1
    for mask, key in [(valid, "overall"), (far, "distant_new"), (outer, "outer_distant_new")]:
        require((mask.sum(), (fire & mask).sum()) == src.SUPPORT[key], "Population changed")
    left, right, changed, _ = next(pair for pair in pairs if
                                   (pair[0][0], pair[1][0]) == (315, 327))
    require(np.array_equal(target[left], target[right]), "Inconsistent paired labels")
    require(np.array_equal(prev[left], prev[right]), "Inconsistent paired inputs")
    data["windows"] = np.array([[i, r.indices(64)[0], c.indices(64)[0]]
                               for i, r, c in (right, left)], dtype="<i4")
    data["changed"] = changed & (prev[left] == 0) & (target[left] == 1)
    data["targets"] = target[ids]
    data["category"] = ((prev == 0).astype("u1") + far)[fire]
    data["gallery"] = np.stack([maps[k][ids] for k in MODELS])
    data["paired"] = np.stack([maps[k][fire] for k in MODELS])
    for i, k in enumerate(MODELS):
        scores = maps[k].astype(float)
        model = record["models"][k]
        metrics = model["groups"]["overall"]
        fit = model["fit"]
        p = scores[valid]
        y = fire[valid]
        hit = p >= fit["threshold"]
        require((hit & y).sum() == metrics["screened_tp"] and
                (hit & ~y).sum() == metrics["screened_fp"], "Cutoff mismatch")
        q = expit(fit["slope"] * logit(np.clip(p, 1e-6, 1-1e-6)) + fit["intercept"])
        for name, v in (("raw", p), ("scaled", q)):
            require(abs(np.mean((v-y)**2)-metrics[name + "_brier"]) < 1e-10, "Brier mismatch")
        data["curve" + str(i)] = np.array(curve(p, y), dtype="<i4")
        rows = budgets(scores, valid, fire, outer, study["budgets"][k])
        data["budgets" + str(i)] = np.array(json.dumps(rows, separators=(",", ":")))
        print("Verified", k, "on", len(p), "known pixels", flush=True)
    return data


def benchmarks(root):
    """Keep just the published columns used by the model comparison charts."""
    revision = read("phase10.json")["source_commit"]

    def rows(name):
        raw = subprocess.check_output(
            ["git", "show", f"{revision}:results/phase10_final/{name}.csv"], cwd=root
        )
        return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))

    efficiency = {r["case"]: r for r in rows("efficiency")}
    cost = []
    for row in rows("ensembles"):
        name = row["group"]
        stats = efficiency[name]
        cost.append(dict(name=name, params=int(stats["params"]),
                         ms=float(stats["gpu1_ms"]), passes=int(stats["passes"])))
    return dict(revision=revision, cost=cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT, help="Original experiment checkout")
    parser.add_argument("--out", type=Path, help="Write a new input directory instead of checking")
    args = parser.parse_args()
    arrays, scores = illustrations(args.repo), benchmarks(args.repo)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(args.out / "context.npz", **arrays)
        (args.out / "benchmarks.json").write_text(
            json.dumps(scores, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"Saved the official test chart subset to {args.out}")
        return
    with np.load(DATA / "context.npz", allow_pickle=False) as saved:
        if set(saved) != set(arrays):
            raise ValueError("Different context fields")
        for key, value in arrays.items():
            np.testing.assert_array_equal(saved[key], value, strict=True, err_msg=key)
    if scores != json.loads((DATA / "benchmarks.json").read_text("utf-8")):
        raise ValueError("Archived model benchmarks changed")
    print("Gallery, matched elevations, decisions, budgets and costs match the original inputs.")


if __name__ == "__main__":
    main()
