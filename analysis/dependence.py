"""How much do the conclusions rest on treating pairs of tiles as independent?

Added after review, selects nothing. Test tiles that share any exact 6x6 patch of varying elevation,
at any shift and on any date, are linked, and the connected tiles form one terrain cluster. The matched
gaps of both released ensembles are resampled by cluster instead of by pair, and the largest cluster is
dropped. The AP differences between the ensembles get the paired intervals that the ranking tables lack.
"padding" adds the matched gap of the retrained full-tile SegFormer after zero padding is replaced.
"away" resamples the 61 original tiles with an off-center fire by terrain cluster. --away updates only that part.
"moved" does the same for every other test input of offcenter.py and today_center.py. --moved updates only that part.
"central_share" tells how often the 25 windows of window_average.py hold a matched positive in their central square.
--share updates only that part and needs no GPU.
"""

import argparse
import json
from functools import partial

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src.constants import INPUT_CHANNELS
from . import context_control as context
from . import official_test as source
from . import segformer_training as transformer
from . import shift_training as unet
from . import spatial_study as spatial
from .offcenter import KINDS, MOVES, compare, cut, intervals, networks
from .overlap import matched_counts
from .today_center import centers
from .window_average import MOVES as STEPS

JSON = spatial.cs.OUT / "dependence.json"
PATCH = 6


def terrain(raw):
    """Cluster label per tile. Patches with a relief of 5 m or less are ignored."""
    e = np.array(raw[:, INPUT_CHANNELS.index("elevation")], dtype=np.float32)+0
    code = e.view(np.uint32).astype(np.uint64)
    for axis in (2, 1):
        n = code.shape[axis]-PATCH+1
        total = np.zeros([n if k == axis else size for k, size in enumerate(code.shape)], np.uint64)
        for k in range(PATCH):
            total = total*np.uint64(1099511628211)+np.take(code, range(k, k+n), axis)
        code = total
    view = np.lib.stride_tricks.sliding_window_view(e, (PATCH, PATCH), axis=(1, 2))
    keep = view.max((-1, -2))-view.min((-1, -2)) > 5
    tile = np.broadcast_to(np.arange(len(e))[:, None, None], code.shape)[keep]
    order = np.argsort(code[keep], kind="stable")
    code, tile = code[keep][order], tile[order]
    same = code[1:] == code[:-1]
    a, b = tile[:-1][same], tile[1:][same]
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(e),)*2), directed=False)[1]


def gap(rows, unit):
    """Recall gap with intervals from whole units. rows holds positives, central and outer hits per pair."""
    counts = np.stack([np.bincount(unit, weights=c) for c in rows.T], 1)
    counts = counts[counts[:, 0] > 0]
    d = np.vstack(list(spatial.resample(counts)))
    rest = np.delete(counts, counts[:, 0].argmax(), 0).sum(0)
    return dict(units=len(counts), largest_share=float(counts[:, 0].max()/counts[:, 0].sum()),
                gap=float((rows[:, 1]-rows[:, 2]).sum()/rows[:, 0].sum()),
                gap_ci=spatial.interval((d[:, 1]-d[:, 2])/d[:, 0]), without_largest=float((rest[1]-rest[2])/rest[0]))


def away():
    """The retrained arms on tiles whose next-day fire is outside the middle 16x16 block."""
    x, prev, y = unet.tiles(unet.recipe()[0], "test")
    cluster = terrain(np.load(context.DATA/"test_x.npy", mmap_mode="r"))
    middle = np.zeros((64, 64), bool)
    middle[24:40, 24:40] = True
    keep = (y == 1).any((1, 2)) & ~((y == 1) & middle).any((1, 2))
    fires = np.bincount(cluster[keep], weights=(y[keep] == 1).sum((1, 2)))
    out = dict(tiles=int(keep.sum()), clusters=int((fires > 0).sum()), largest_share=float(fires.max()/fires.sum()))
    for kind in KINDS:
        scores = {k: context.score(v, x[keep], device="cuda", batch=64) for k, v in networks(kind).items()}
        out[kind] = compare(scores, prev[keep], y[keep], cluster[keep])
    return out


def share():
    """Part of the averaged windows that hold a matched test positive in the central square, per view."""
    raw = np.load(context.DATA/"test_x.npy", mmap_mode="r")
    y, prev = np.load(context.DATA/"test_y.npy"), np.array(raw[:, context.FIRE])
    r, c = np.ogrid[:64, :64]
    seen, middle = (sum(((r-i >= a) & (r-i < b) & (c-j >= a) & (c-j < b)).astype(int) for i, j in STEPS) for a, b in ((0, 64), (16, 48)))
    part, views = middle/seen, dict(center=[], outer=[])
    for left, right, changed, center in spatial.geometry(raw)[1][1]:
        keep = changed & (prev[left] == 0) & (prev[right] == 0) & (y[left] == 1)
        a, b, first = part[left[1:]][keep], part[right[1:]][keep], center[keep]
        views["center"].append(np.where(first, a, b))
        views["outer"].append(np.where(first, b, a))
    return {k: float(np.concatenate(v).mean()) for k, v in views.items()}


def alone(nets, x, prev, y, case):
    """AP of every single network of the training arms on one set of windows."""
    size, index, rows, cols = case
    scores, target = {f"{arm}_{s}": [] for arm in unet.ARMS for s in unet.SEEDS}, []
    for part in np.array_split(np.arange(len(index)), len(index)//512+1):
        a, _, t = cut(x, prev, y, size, index[part], rows[part], cols[part])
        target.append(t)
        for arm in unet.ARMS:
            for seed, net in zip(unet.SEEDS, nets[arm]):
                scores[f"{arm}_{seed}"].append(context.score([net], a.astype(np.float32), device="cuda", batch=64))
    y = np.concatenate(target)
    return {k: source.ap(np.concatenate(v)[y != -1].astype(float), y[y != -1] == 1) for k, v in scores.items()}


def moved():
    """The retrained arms on the original tiles and on every moved window, resampled by terrain cluster."""
    x, prev, y = unet.tiles(unet.recipe()[0], "test")
    cluster = terrain(np.load(context.DATA/"test_x.npy", mmap_mode="r"))
    n, (r, c) = np.arange(len(y)), centers(prev)
    shifts = np.random.default_rng(spatial.SEED).integers(-32, 33, (2, len(y)*MOVES))
    cases = dict(tile=(64, n, 0*n, 0*n), shift=(64, np.tile(n, MOVES), *shifts),
                 quarter=(32, np.tile(n, 4), np.repeat([0, 0, 32, 32], len(y)), np.repeat([0, 32, 0, 32], len(y))),
                 today=(64, n, r-31, c-31), today32=(32, n, np.clip(r-15, 0, 32), np.clip(c-15, 0, 32)))
    out = dict(clusters=int(cluster.max()+1))
    for kind in KINDS:
        nets, row = networks(kind), out.setdefault(kind, {})
        for name, (size, index, rows, cols) in cases.items():
            scores, before, target = {k: [] for k in nets}, [], []
            for part in np.array_split(np.arange(len(index)), len(index)//512+1):
                a, p, t = cut(x, prev, y, size, index[part], rows[part], cols[part])
                before.append(p)
                target.append(t)
                for k, v in nets.items():
                    scores[k].append(context.score(v, a.astype(np.float32), device="cuda", batch=64))
            row[name] = compare({k: np.concatenate(v) for k, v in scores.items()}, np.concatenate(before),
                                np.concatenate(target), cluster[index])
            if name == "shift":
                row[name]["single_ap"] = alone(nets, x, prev, y, cases[name])
            print(kind, name, json.dumps(row[name]), flush=True)
    return out


def run():
    import torch
    raw = np.load(context.DATA/"test_x.npy", mmap_mode="r")
    y, prev = np.load(context.DATA/"test_y.npy"), np.array(raw[:, context.FIRE])
    ids, (_, pairs, _) = spatial.geometry(raw)
    pairs, cluster = list(pairs), terrain(raw)
    owner = cluster[[left[0] for left, *_ in pairs]]
    single = np.arange(len(pairs))
    maps, out = {}, dict(clusters=int(cluster.max()+1), matched={}, ranking={})
    for model in (source.UNET, source.TRIO):
        if model == source.UNET:
            release, nets = context.network(context.PACKAGE, "cuda")
            score = partial(context.score, nets, device="cuda")
        else:
            release, nets = context.ensemble(context.ENSEMBLE, "cuda")
            score = partial(context.score, nets, device="cuda", batch=32, mixed=False)
        stats = release.load_stats(context.DATA)
        p = maps[model] = score(np.stack([context.prepare(release, stats, t) for t in raw])).astype(float)
        rows = matched_counts(pairs, prev, y, p, source.load()["models"][model]["fit"]["threshold"])[:, 1:4]
        out["matched"][model] = dict(pairs=gap(rows, single), terrain=gap(rows, owner))
    d = np.concatenate([unet.distance(torch.from_numpy(np.array(q) == 1)).numpy() for q in np.array_split(prev, 8)])
    new = (y != -1) & (prev == 0)
    for name, keep in (("ap", y != -1), ("new_ap", new), ("distant_ap", new & np.isfinite(d) & (d > 5))):
        flat, lit = {k: p[keep] for k, p in maps.items()}, y[keep] == 1
        row = out["ranking"][name] = {k: source.ap(p, lit) for k, p in flat.items()}
        for unit, label in ((ids, "groups"), (cluster, "terrain")):
            where = np.broadcast_to(np.asarray(unit)[:, None, None], y.shape)[keep]
            row[label] = intervals(flat, lit, where)[source.TRIO]
    # The retrained SegFormer control after the padding change, at its original number of alerts.
    x = unet.tiles(unet.recipe()[0], "test")[0]
    nets = transformer.networks()["tile"]
    for net in nets:
        for m in net.modules():
            if isinstance(m, torch.nn.Conv2d) and any(m.padding):
                m.padding_mode = "replicate"
    p = context.score(nets, x, device="cuda", batch=64).astype(float)
    alerts = transformer.load()["ensembles"]["test"]["tile"]["new_alerts"]
    rows = matched_counts(pairs, prev, y, p, float(np.partition(p[new], -alerts)[-alerts]))[:, 1:4]
    out["padding"] = dict(center=float(rows[:, 1].sum()/rows[:, 0].sum()), outer=float(rows[:, 2].sum()/rows[:, 0].sum()),
                          **gap(rows, single))
    out["away"], out["moved"], out["central_share"] = away(), moved(), share()
    return out


def load():
    d = json.loads(JSON.read_bytes())
    for model, row in d["matched"].items():
        source.require(row["pairs"]["units"] == 98 and row["terrain"]["units"] < 98, "Different matched pairs")
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--away", action="store_true")
    parser.add_argument("--moved", action="store_true")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    if args.run or args.away or args.moved or args.share:
        d = run() if args.run else json.loads(JSON.read_bytes())
        if args.away:
            d["away"] = away()
        if args.moved:
            d["moved"] = moved()
        if args.share:
            d["central_share"] = share()
        JSON.write_text(json.dumps(d, indent=1) + "\n", encoding="utf8", newline="\n")
    print(json.dumps(load(), indent=1))
