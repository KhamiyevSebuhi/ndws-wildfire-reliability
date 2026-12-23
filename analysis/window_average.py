"""Two references for the off-center tests: a rule without a network, and averaging over windows.

Added after offcenter.py. The rule ranks pixels by the distance to today's nearest fire that is
visible in the input. Averaging keeps the trained networks. It moves each input by -32, -16, 0, 16
and 32 cells on both axes, fills new cells as shift_training does, scores the 25 windows and gives
every pixel the mean score of the windows that contain it. The inputs are the full tiles and
the randomly shifted windows of offcenter.py (same seed). The matched gap uses the cutoff that
keeps the number of new-fire alerts of the full-tile arm.
"""

import argparse
import json

import numpy as np

from . import context_control as context
from . import offcenter as off
from . import official_test as source
from . import spatial_study as spatial
from .overlap import matched_counts

JSON = spatial.cs.OUT / "window_average.json"
MOVES = tuple((r, c) for r in (-32, -16, 0, 16, 32) for c in (-32, -16, 0, 16, 32))
ARMS = ("tile", "crop")


def average(nets, x, prev, y):
    total = {k: np.zeros(y.shape) for k in ARMS}
    seen, n = np.zeros((64, 64)), len(y)
    for r, c in MOVES:
        a = off.cut(x, prev, y, 64, np.arange(n), np.full(n, r), np.full(n, c))[0].astype(np.float32)
        rows, cols = slice(max(r, 0), min(64, 64+r)), slice(max(c, 0), min(64, 64+c))
        view = slice(rows.start-r, rows.stop-r), slice(cols.start-c, cols.stop-c)
        for k in ARMS:
            total[k][:, rows, cols] += context.score(nets[k], a, device="cuda", batch=128)[:, view[0], view[1]]
        seen[rows, cols] += 1
    return {k: v/seen for k, v in total.items()}


def quality(p, prev, y):
    known, new = y != -1, (y != -1) & (prev == 0)
    return dict(ap=source.ap(p[known], y[known] == 1), new_ap=source.ap(p[new], y[new] == 1))


def run(split):
    data, out = off.unet.recipe()[0], dict(distance={}, average={})
    x, prev, y = off.unet.tiles(data, split)
    group, plan = spatial.geometry(np.load(context.DATA/f"{split}_x.npy", mmap_mode="r"))[:2]
    pairs, n, new = list(plan[1]), len(y), (y != -1) & (prev == 0)
    rng = np.random.default_rng(spatial.SEED)
    r, c = rng.integers(-32, 33, (2, n*off.MOVES))
    parts = [off.cut(x, prev, y, 64, i % n, r[i], c[i]) for i in np.array_split(np.arange(2*n), 8)]
    sx, sp, sy = (np.concatenate([p[k] for p in parts]) for k in range(3))
    quarter = [off.cut(x, prev, y, 32, np.arange(n), np.full(n, a), np.full(n, b)) for a in (0, 32) for b in (0, 32)]
    middle = np.zeros((64, 64), bool)
    middle[24:40, 24:40] = True
    away = (y == 1).any((1, 2)) & ~((y == 1) & middle).any((1, 2))
    for name, near, p, t in (("tile", x[:, 12], prev, y), ("away", x[away, 12], prev[away], y[away]),
                             ("shift", sx[:, 12], sp, sy),
                             ("quarter", *(np.concatenate(q) for q in ([q[0][:, 12] for q in quarter],
                                                                       [q[1] for q in quarter], [q[2] for q in quarter])))):
        out["distance"][name] = dict(fires=int((t == 1).sum()), **quality(near, p, t))
    for kind in off.KINDS:
        nets, row = off.networks(kind), out["average"].setdefault(kind, {})
        for name, a, p, t in (("tile", x, prev, y), ("shift", sx, sp, sy)):
            scores = average(nets, a, p, t)
            row[name] = {k: quality(v, p, t) for k, v in scores.items()}
            if name == "tile":
                count = off.json_alerts(kind, split, "tile")
                for k, v in scores.items():
                    cutoff = float(np.partition(v[new], -count)[-count])
                    rows = matched_counts(pairs, prev, y, v, cutoff)[:, 1:4]
                    d = np.vstack(list(spatial.resample(rows)))
                    d = d[d[:, 0] > 0]
                    row[name][k].update(center=float(rows[:, 1].sum()/rows[:, 0].sum()), outer=float(rows[:, 2].sum()/rows[:, 0].sum()),
                                        gap_ci=spatial.interval((d[:, 1]-d[:, 2])/d[:, 0]))
                row["away"] = {k: quality(v[away], prev[away], y[away]) for k, v in scores.items()}
            print(split, kind, name, row[name], row.get("away") if name == "tile" else "", flush=True)
    return out


def load():
    d, old = json.loads(JSON.read_bytes()), off.load()["windows"]["unet"]
    for split, row in d.items():
        for name, m in row["distance"].items():
            source.require(m["fires"] == old[split][name]["fires"], "Different windows")
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    if parser.parse_args().run:
        JSON.write_text(json.dumps({s: run(s) for s in ("test", "val")}, indent=1) + "\n", encoding="utf8", newline="\n")
    print(json.dumps(load(), indent=1))
