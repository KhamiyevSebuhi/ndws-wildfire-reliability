"""Properties of the evaluation splits behind the scores.

1. Terrain: how many validation and test tiles show ground that also appears in training?
   Elevation must agree exactly over a translated area of at least half a tile.
   Flat anchor runs are skipped, so the counts are lower bounds.
2. Fit population: the overlap screen changes the fire rate of the tiles that set the
   cutoff. Refit the cutoff without the screen and read the test effect off the saved curve.
3. Views: how many test positives repeat an observation from an overlapping tile, how far the
   matched pairs shift, and which calibrated probability the same pixel gets in each view.
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.constants import INPUT_CHANNELS
from src.metrics import best_f1_threshold
from . import calibration_study as cal
from .inputs import ROOT
from .overlap import _slices, separate, translated_pairs, windows_from_pairs
from .reliability import partition

JSON = cal.OUT / "split_audit.json"
DATA = ROOT.parent / "ndws-wildfire-reliability/data/processed"
ELEVATION, NDVI = (INPUT_CHANNELS.index(k) for k in ("elevation", "NDVI"))
RUN, DISTINCT, PARTS = 8, 50, 3
FIRE = 11


def keys(e):
    """Hash every horizontal run of eight elevations. Exact equality is tested afterwards."""
    bits = (e + np.float32(0)).view(np.uint32).astype(np.uint64)
    n = e.shape[-1] - RUN + 1
    out = np.zeros((*e.shape[:-1], n), np.uint64)
    for k in range(RUN):
        out = out * np.uint64(1099511628211) + bits[..., k:k+n]
    return out


def terrain(job):
    """An overlap of two shifted tiles touches a corner, so it contains one of four anchors."""
    data, split, part = job
    a = np.load(Path(data) / "train_x.npy", mmap_mode="r")
    b = np.load(Path(data) / f"{split}_x.npy", mmap_mode="r")
    y = np.load(Path(data) / f"{split}_y.npy")
    own = np.arange(part, len(b), PARTS)
    ea, eb = np.array(a[:, ELEVATION]), np.array(b[own, ELEVATION])
    n = ea.shape[-1]
    varied = np.array([len(np.unique(t)) >= DISTINCT for t in ea])
    index = defaultdict(list)
    for r in (n//4, 3*n//4):
        k = keys(ea[:, r])
        for c in (n//4, 3*n//4):
            rough = (np.diff(np.sort(ea[:, r, c:c+RUN], axis=1), axis=1) > 0).sum(1) >= 3
            for i in np.flatnonzero(varied & rough):
                index[int(k[i, c])].append((i, r, c))
    codes = np.array(list(index), np.uint64)
    linked, same = np.zeros(len(own), bool), np.zeros(len(own), bool)
    for j, tile in enumerate(eb):
        k = keys(tile)
        seen = set()
        green = np.array(b[own[j], NDVI])
        for u, v in zip(*np.nonzero(np.isin(k, codes))):
            for i, r, c in index[int(k[u, v])]:
                dy, dx = int(u)-r, int(v)-c
                if (i, dy, dx) in seen or 2*(n-abs(dy))*(n-abs(dx)) < n*n:
                    continue
                seen.add((i, dy, dx))
                (yr, ys), (xr, xs) = _slices(n, dy), _slices(n, dx)
                patch = tile[ys, xs]
                if not np.array_equal(ea[i, yr, xr], patch):
                    continue
                if not linked[j] and len(np.unique(patch)) < DISTINCT:
                    continue
                linked[j] = True
                if np.array_equal(a[i, NDVI, yr, xr], green[ys, xs]):
                    same[j] = True
                    break
            if same[j]:
                break
    fire = (y[own] == 1).sum((1, 2))
    return split, dict(tiles=len(own), terrain_in_train=int(linked.sum()),
                       positives=int(fire.sum()), terrain_positives=int(fire[linked].sum()),
                       terrain_and_ndvi_in_train=int(same.sum()), ndvi_positives=int(fire[same].sum()))


def fit_population(data):
    y = np.load(data / "val_y.npy")
    x = np.load(data / "val_x.npy", mmap_mode="r")
    selection, assess = partition(len(y))
    kept = separate(x, selection, assess)[0]
    rate = lambda t: float((t == 1).sum() / (t != -1).sum())
    out = dict(tiles=dict(selection=len(selection), retained=len(kept), assessment=len(assess)),
               fire_rate=dict(selection=rate(y[selection]), retained=rate(y[kept]),
                              assessment=rate(y[assess])))
    p = np.load(ROOT.parent / "ndws-wildfire-reliability/models/NDWS_Sanan_v1/val_pred.npy")
    curve = cal.load()["areas"]["overall"]["models"][cal.source.UNET]
    result = {}
    for name, tiles in (("retained", kept), ("selection", selection)):
        cut = float(best_f1_threshold(p[tiles], y[tiles])[0])
        t, tp, fp = min(curve["sweep"], key=lambda row: abs(row[0]-cut))
        result[name] = dict(cutoff=cut, curve_cutoff=t, recall=tp/curve["positives"],
                            f1=2*tp/(curve["positives"]+tp+fp))
    return dict(out, proximity_test=result)


def views(data):
    """Same-day overlap only, so the repeat counts are lower bounds for repeated ground."""
    out = {}
    for split in ("test", "val"):
        x = np.load(data / f"{split}_x.npy", mmap_mode="r")
        y, prev = np.load(data / f"{split}_y.npy"), np.array(x[:, FIRE])
        n = y.shape[-1]
        edges = list(translated_pairs(x))
        repeat = np.zeros(y.shape, bool)
        for _, j, dy, dx, _ in edges:
            repeat[j, _slices(n, dy)[1], _slices(n, dx)[1]] = True
        ids, _ = cal.connected(x, edges)
        r, c = np.indices((n, n))
        border = np.minimum.reduce([r, c, n-1-r, n-1-c])
        if split == "val":
            p = np.load(ROOT.parent / "ndws-wildfire-reliability/models/NDWS_Sanan_v1/val_pred.npy").astype(float)
            fit = cal.source.load()["models"][cal.source.UNET]["fit"]
            p = np.clip(p, 1e-6, 1-1e-6)
            p = 1/(1+np.exp(-(fit["slope"]*np.log(p/(1-p)) + fit["intercept"])))
            seen = np.zeros(4)
        fires, shifts, depth = [], [], []
        for left, right, keep, central in windows_from_pairs(n, np.arange(len(x)), ids, edges):
            clear = keep & (prev[left] == 0) & (y[left] != -1)
            fire = clear & (y[left] == 1)
            fires.append(int(fire.sum()))
            shifts.append(max(abs((a.start or 0)-(b.start or 0)) for a, b in zip(left[1:], right[1:])))
            a, b = border[left[1:]], border[right[1:]]
            depth.append(np.stack([np.where(central, a, b)[fire], np.where(central, b, a)[fire]]))
            if split == "val":
                a, b = p[left], p[right]
                seen += [clear.sum(), fire.sum(), np.where(central, a, b)[clear].sum(),
                         np.where(central, b, a)[clear].sum()]
        depth = np.median(np.hstack(depth), axis=1)
        top = sorted(fires, reverse=True)
        out[split] = dict(positives=int((y == 1).sum()), repeated_positives=int((repeat & (y == 1)).sum()),
                          new_positives=int(((y == 1) & (prev == 0)).sum()),
                          repeated_new_positives=int((repeat & (y == 1) & (prev == 0)).sum()),
                          pairs=len(fires), matched_positives=sum(fires), top_two=sum(top[:2]), top_ten=sum(top[:10]),
                          median_shift=float(np.median(shifts)),
                          median_shift_of_positives=float(np.median(np.repeat(shifts, fires))),
                          median_border_distance=dict(center=float(depth[0]), outer=float(depth[1])))
        if split == "val":
            out[split]["proximity_calibrated"] = dict(pixels=int(seen[0]), observed=seen[1]/seen[0],
                                                      center=seen[2]/seen[0], outer=seen[3]/seen[0])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--views", action="store_true", help="Recompute only the overlap statistics")
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    if args.run:
        totals = {}
        with ProcessPoolExecutor(2*PARTS) as pool:
            jobs = pool.map(terrain, [(str(args.data), s, k) for s in ("test", "val") for k in range(PARTS)])
            result = dict(fit=fit_population(args.data), terrain=totals, views=views(args.data))
            for split, row in jobs:
                old = totals.get(split, dict.fromkeys(row, 0))
                totals[split] = {k: old[k] + v for k, v in row.items()}
        JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")
    elif args.views:
        result = json.loads(JSON.read_bytes())
        result["views"] = views(args.data)
        JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")
    print(json.dumps(json.loads(JSON.read_bytes()), indent=2))


if __name__ == "__main__":
    main()
