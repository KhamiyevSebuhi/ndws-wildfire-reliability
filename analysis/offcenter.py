"""Are networks without the position cue better when the fire is not in the middle of the input?

Added after all other results, because the earlier tests score full tiles only. The networks of
shift_training and segformer_training are frozen. Three kinds of input come from the same tiles.
  tile      the original tile
  quarter   its four 32x32 quarters, scored separately. They cover the pixels of the tile exactly
            once and contain no filled cells, but show less context.
  shift     the tile moved by up to 32 cells on each axis, two random moves per tile, with the
            edge fill of shift_training. The fill is new to every network except the shift arm.
"away" keeps the original tiles whose next-day fire lies entirely outside the middle 16x16 block.
The label selects them, so this shows the cost of a wrong cue and not operational skill.

--train adds a control, "fewer": full tiles whose loss sees only the labels of one random 32x32
window. It keeps the frame but has the supervision of the crop arm. Seeds 43 to 45, 15 epochs.
Intervals resample the groups of overlapping tiles and keep all arms paired.
"""

import argparse
import json
from functools import partial

import numpy as np

from . import context_control as context
from . import official_test as source
from . import segformer_training as transformer
from . import shift_training as unet
from . import spatial_study as spatial
from .inputs import ROOT
from .overlap import matched_counts

JSON = spatial.cs.OUT / "offcenter.json"
RUNS = ROOT / "handoff/fewer_labels"
ARMS = (*unet.ARMS, "fewer")
KINDS = ("unet", "segformer")
DRAWS, MOVES, LEVELS = 2000, 2, 3000


def train(kind):
    import torch
    from src.train import masked_focal
    data = unet.recipe()[0]
    pack, val = unet.load_train(data, torch.device("cuda")), unet.tiles(data, "val")
    RUNS.mkdir(parents=True, exist_ok=True)
    extra = {} if kind == "unet" else dict(build=partial(transformer.network, True), objective=masked_focal,
                                           batch=transformer.BATCH)
    for seed in unet.SEEDS:
        name = RUNS/f"{kind}_{seed}"
        if not name.with_suffix(".json").exists():
            log, state = unet.fit("fewer", seed, pack, val, **extra)
            torch.save(state, name.with_suffix(".pt"))
            name.with_suffix(".json").write_text(json.dumps(log, indent=1))


def networks(kind):
    import torch
    nets = (unet if kind == "unet" else transformer).networks()
    nets["fewer"] = []
    for seed in unet.SEEDS:
        net = unet.recipe()[2]() if kind == "unet" else transformer.network()
        net.load_state_dict(torch.load(RUNS/f"{kind}_{seed}.pt", map_location="cpu", weights_only=True))
        nets["fewer"].append(net.cuda().eval())
    return nets


def cut(x, prev, y, size, index, rows, cols):
    """Windows of the normalized tiles. Distance uses only the fire inside the window."""
    import torch
    r = rows[:, None]+np.arange(size)
    c = cols[:, None]+np.arange(size)
    inside = ((r >= 0) & (r < 64))[:, :, None] & ((c >= 0) & (c < 64))[:, None]
    i, r, c = index[:, None, None], r.clip(0, 63)[:, :, None], c.clip(0, 63)[:, None]
    p, t = np.where(inside, prev[i, r, c], -1), np.where(inside, y[i, r, c], -1)
    a = x[i, :, r, c].transpose(0, 3, 1, 2).copy()
    a[:, context.FIRE] = p == 1
    d = np.concatenate([unet.distance(torch.from_numpy(q == 1)).numpy() for q in np.array_split(p, len(p)//256+1)])
    a[:, 12] = 1/(1+d)
    return a, p, t


def intervals(scores, lit, unit):
    """AP change from the tile arm. Scores are binned finely, whole units are redrawn."""
    names, units = list(scores), np.unique(unit, return_inverse=True)[1]
    n, draws = units.max()+1, {}
    rng = np.random.default_rng(spatial.SEED)
    weight = np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(DRAWS)]).astype(np.float32)
    for name in names:
        p = scores[name]
        q = np.linspace(0, 1, LEVELS//2)
        edges = np.unique(np.r_[np.quantile(p[lit], q), np.quantile(p, q)])
        level = len(edges)-np.searchsorted(edges, p, side="right")          # 0 holds the highest scores
        k, size = units*(len(edges)+1)+level, n*(len(edges)+1)
        total = np.bincount(k, minlength=size).reshape(n, -1).astype(np.float32)
        hits = np.bincount(k[lit], minlength=size).reshape(n, -1).astype(np.float32)
        seen, tp = np.cumsum(weight @ total, 1, dtype=np.float64), np.cumsum(weight @ hits, 1, dtype=np.float64)
        gain = np.diff(tp, prepend=0, axis=1)
        draws[name] = (gain*tp/np.maximum(seen, 1)).sum(1)/np.maximum(tp[:, -1], 1)
    return {name: spatial.interval(draws[name]-draws[names[0]]) for name in names[1:]}


def compare(scores, prev, y, unit):
    """AP and AP-new of every arm with paired intervals for the change from the first."""
    out = dict(pixels=int((y != -1).sum()), fires=int((y == 1).sum()), new_fires=int(((y == 1) & (prev == 0)).sum()))
    unit = np.broadcast_to(unit[:, None, None], y.shape)
    for key, keep in (("ap", y != -1), ("new_ap", (y != -1) & (prev == 0))):
        flat, lit = {k: p[keep].astype(float) for k, p in scores.items()}, y[keep] == 1
        out[key] = {k: source.ap(p, lit) for k, p in flat.items()}
        out[key+"_change_ci"] = intervals(flat, lit, unit[keep])
    return out


def off_center():
    data, out = unet.recipe()[0], {}
    for kind in KINDS:
        nets = networks(kind)
        for split in ("val", "test"):
            x, prev, y = unet.tiles(data, split)
            group = spatial.geometry(np.load(context.DATA/f"{split}_x.npy", mmap_mode="r"))[0]
            group, n = np.asarray(group), len(y)
            rng = np.random.default_rng(spatial.SEED)
            cases = dict(quarter=(32, np.tile(np.arange(n), 4), np.repeat([0, 0, 32, 32], n), np.repeat([0, 32, 0, 32], n)),
                         shift=(64, np.tile(np.arange(n), MOVES), *rng.integers(-32, 33, (2, n*MOVES))))
            row = out.setdefault(kind, {})[split] = {}
            full = {k: context.score(v, x, device="cuda", batch=64) for k, v in nets.items()}
            row["tile"] = compare(full, prev, y, group)
            middle = np.zeros((64, 64), bool)
            middle[24:40, 24:40] = True
            away = (y == 1).any((1, 2)) & ~((y == 1) & middle).any((1, 2))
            row["away"] = dict(tiles=int(away.sum()), **compare({k: p[away] for k, p in full.items()}, prev[away], y[away], group[away]))
            for name, (size, index, r, c) in cases.items():
                scores, before, target = {k: [] for k in nets}, [], []
                for part in np.array_split(np.arange(len(index)), len(index)//512+1):
                    a, p, t = cut(x, prev, y, size, index[part], r[part], c[part])
                    before.append(p)
                    target.append(t)
                    for k, v in nets.items():
                        scores[k].append(context.score(v, a.astype(np.float32), device="cuda", batch=64))
                row[name] = compare({k: np.concatenate(v) for k, v in scores.items()}, np.concatenate(before),
                                    np.concatenate(target), group[index])
            print(kind, split, {k: {a: round(v, 3) for a, v in m["ap"].items()} for k, m in row.items()}, flush=True)
    return out


def supervision():
    """The fewer-labels control on full tiles: matched views at the alerts of the tile arm."""
    data, out = unet.recipe()[0], {}
    for kind in KINDS:
        nets = networks(kind)
        for split in ("val", "test"):
            x, prev, y = unet.tiles(data, split)
            pairs = list(spatial.geometry(np.load(context.DATA/f"{split}_x.npy", mmap_mode="r"))[1][1])
            new = (y != -1) & (prev == 0)
            single, alerts = {}, None
            for name, group in (("tile", nets["tile"]), ("fewer", nets["fewer"]),
                                *((f"{a}_{s}", [n]) for a in ("tile", "fewer") for s, n in zip(unet.SEEDS, nets[a]))):
                p = context.score(group, x, device="cuda", batch=64).astype(float)
                count = json_alerts(kind, split, "tile" if "_" not in name else "tile_"+name.split("_")[1])
                t = float(np.partition(p[new], -count)[-count])
                rows = matched_counts(pairs, prev, y, p, t)[:, 1:4]
                d = np.vstack(list(spatial.resample(rows)))
                d = d[d[:, 0] > 0]
                single[name] = dict(ap=source.ap(p[y != -1], y[y != -1] == 1), new_ap=source.ap(p[new], y[new] == 1),
                                    center=float(rows[:, 1].sum()/rows[:, 0].sum()), outer=float(rows[:, 2].sum()/rows[:, 0].sum()),
                                    gap_ci=spatial.interval((d[:, 1]-d[:, 2])/d[:, 0]))
            out.setdefault(kind, {})[split] = single
            print(kind, split, {k: [round(v[x], 4) for x in ("ap", "new_ap", "center", "outer")] for k, v in single.items()}, flush=True)
    return out


def json_alerts(kind, split, name):
    d = (unet if kind == "unet" else transformer).load()
    return d["single" if "_" in name else "ensembles"][split][name]["new_alerts"]


def load():
    d = json.loads(JSON.read_bytes())
    for kind, module in (("unet", unet), ("segformer", transformer)):
        for split, arms in module.load()["ensembles"].items():
            for arm, m in arms.items():
                source.require(abs(m["ap"]-d["windows"][kind][split]["tile"]["ap"][arm]) < 1e-3, "Different scores")
            source.require(d["windows"][kind][split]["quarter"]["fires"] == d["windows"][kind][split]["tile"]["fires"],
                           "Quarters must cover each pixel once")
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", choices=KINDS)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.train:
        train(args.train)
    if args.run:
        names = [f"{k}_{s}" for k in KINDS for s in unet.SEEDS]
        JSON.write_text(json.dumps(dict(
            runs={n: json.loads((RUNS/f"{n}.json").read_text()) for n in names},
            weights={n: context.digest(RUNS/f"{n}.pt") for n in names},
            supervision=supervision(), windows=off_center()), indent=1) + "\n", encoding="utf8", newline="\n")
    if JSON.exists():
        print(json.dumps(load()["windows"], indent=1))
