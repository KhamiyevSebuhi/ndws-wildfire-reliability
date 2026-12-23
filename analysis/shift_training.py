"""Does training without a fixed frame close the matched-view gap, and at what price?

Three arms use the released proximity recipe and the same seeds, batches and epochs.
  tile   the full 64x64 tile, as released (control)
  shift  the tile moved by up to 32 cells on each axis. New cells repeat the edge of the
         environmental channels, hold no visible fire and carry no label.
  crop   a random 32x32 crop. The crop shows no trace of the frame that it was cut from.
The shift arm can still see where the filled area starts, so crop is the cleaner test.
The proximity layer and the distant-fire mask use only fire visible in the window.

Fixed before training: seeds 43 to 45, 15 epochs, batch 16, the epoch with the best
AP-new on the 1,252 selection tiles, one cutoff per arm from the 789 screened tiles,
and the three-seed mean as the predictor of an arm. Validation and test use whole
tiles. Main outcome: center minus outer recall on the matched pixels. Because recall
depends on the number of alerts, average precision on the same pixels in each view is
reported as well.

Added after the first evaluation: recall at the number of new-fire alerts of the tile arm.
"""

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

from src.metrics import best_f1_threshold
from . import context_control as context
from . import official_test as source
from . import spatial_study as spatial
from .inputs import ROOT
from .overlap import matched_counts, separate
from .reliability import partition

JSON = spatial.cs.OUT / "shift_training.json"
RUNS = ROOT / "handoff/shift_training"
ARMS, SEEDS = ("tile", "shift", "crop"), (43, 44, 45)
EPOCHS, BATCH, SIZE, SHIFT, CROP = 15, 16, 64, 32, 32
FIRE = context.FIRE


def recipe():
    """The released losses, imported from the release package like its network."""
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "src" or k.startswith("src.")}
    sys.path.insert(0, str(context.PACKAGE))
    try:
        from src import data, train
        from src.models.unet import UNET
    finally:
        sys.path.remove(str(context.PACKAGE))
        for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
            del sys.modules[k]
        sys.modules.update(saved)
    return data, train, partial(UNET, in_channels=13, features=[32, 64, 128, 256], auxiliary_count=True)


def distance(fire):
    """Exact distance to visible fire for a batch of masks, infinite without fire."""
    import torch
    n = fire.shape[-1]
    r = torch.arange(n, device=fire.device, dtype=torch.float32)
    square = (r[:, None]-r[None]).square()
    along = torch.where(fire[:, :, None, :], square, torch.inf).amin(-1)      # (B, row, col)
    return (along[:, None] + square[None, :, :, None]).amin(2).sqrt()


def window(arm, x, prev, y, index, rng):
    """One batch of training windows. Labels outside the original tile stay unknown."""
    import torch
    n = CROP if arm == "crop" else SIZE
    low, high = {"shift": (-SHIFT, SHIFT+1), "crop": (0, SIZE-CROP+1)}.get(arm, (0, 1))
    start = torch.randint(low, high, (2, len(index), 1), generator=rng, device=x.device)
    rows, cols = start + torch.arange(n, device=x.device)
    inside = ((rows >= 0) & (rows < SIZE))[:, :, None] & ((cols >= 0) & (cols < SIZE))[:, None]
    rows, cols = rows.clamp(0, SIZE-1)[:, :, None], cols.clamp(0, SIZE-1)[:, None]
    b = index[:, None, None]
    a = x[b, :, rows, cols].permute(0, 3, 1, 2).float()
    p = prev[b, rows, cols].masked_fill(~inside, -1)
    t = y[b, rows, cols].masked_fill(~inside, -1)
    if arm == "fewer":              # the full tile with the labels of one random crop, see offcenter
        corner = torch.randint(0, SIZE-CROP+1, (2, len(index), 1), generator=rng, device=x.device)
        away = torch.arange(n, device=x.device) - corner
        lit = (away >= 0) & (away < CROP)
        t = t.masked_fill(~(lit[0][:, :, None] & lit[1][:, None]), -1)
    a[:, FIRE] = (p == 1).float()
    d = distance(p == 1)
    a = torch.cat((a, (1/(1+d))[:, None]), 1)
    return a, (t == 1).float()[:, None], (t != -1)[:, None], (p == 0)[:, None], (d.isfinite() & (d > 5))[:, None]


def load_train(data, device):
    import torch
    stats = data.load_stats(context.DATA)
    raw = np.load(context.DATA/"train_x.npy", mmap_mode="r")
    x = torch.empty(raw.shape, dtype=torch.float16, device=device)
    prev = torch.empty((len(raw), SIZE, SIZE), dtype=torch.int8, device=device)
    for i in range(0, len(raw), 512):
        part = np.array(raw[i:i+512])
        prev[i:i+512] = torch.from_numpy(part[:, FIRE].astype(np.int8)).to(device)
        x[i:i+512] = torch.from_numpy(np.stack([data.normalize(t, stats) for t in part])).to(device)
    y = torch.from_numpy(np.load(context.DATA/"train_y.npy").astype(np.int8)).to(device)
    return x, prev, y


def tiles(data, split):
    stats = data.load_stats(context.DATA)
    raw = np.load(context.DATA/f"{split}_x.npy", mmap_mode="r")
    return (np.stack([context.prepare(data, stats, t) for t in raw]), np.array(raw[:, FIRE]),
            np.load(context.DATA/f"{split}_y.npy"))


def fit(arm, seed, pack, val, epochs=EPOCHS, steps=None, build=None, objective=None, batch=BATCH):
    """Proximity recipe by default. Another network brings its own objective(logits, target, valid)."""
    import torch
    _, train, unet = recipe()
    build = build or unet
    x, prev, y = pack
    device = x.device
    torch.manual_seed(seed)
    net = build().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    rng = torch.Generator(device).manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    chosen = partition(len(val[2]))[0]
    inputs, before, target = (a[chosen] for a in val)
    new = (before == 0) & (target != -1)
    history, best = [], None
    for epoch in range(1, epochs+1):
        began = time.time()
        net.train()
        total = torch.zeros((), device=device)
        plan = torch.randperm(len(y), generator=order)[:len(y)//batch*batch].view(-1, batch).to(device)
        for index in plan[:steps]:
            a, t, valid, spread, far = window(arm, x, prev, y, index, rng)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits, count = (net(a), None) if objective else net(a, return_count=True)
            known = valid.sum().clamp_min(1)
            if objective:
                loss = objective(logits.float(), t, valid)/known
            else:
                loss = (train.masked_spread_focal(logits, t, valid, spread, far, spread_weight=1.,
                                                  far_positive_multiplier=2.)/known
                        + .002*train.new_fire_count_loss(count, t, valid, spread))
            loss.backward()
            opt.step()
            total += loss.detach()
        net.eval()
        p = context.score([net], inputs, device.type, batch=64)
        row = dict(epoch=epoch, loss=float(total/len(plan[:steps])), new_ap=source.ap(p[new], target[new] == 1),
                   seconds=round(time.time()-began, 1))
        history.append(row)
        print(arm, seed, row, flush=True)
        if best is None or row["new_ap"] > best[0]:
            best = row["new_ap"], epoch, {k: v.cpu().clone() for k, v in net.state_dict().items()}
    return dict(arm=arm, seed=seed, best_epoch=best[1], history=history), best[2]


def train_all():
    import torch
    data = recipe()[0]
    pack, val = load_train(data, torch.device("cuda")), tiles(data, "val")
    RUNS.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for arm in ARMS:
            name = RUNS/f"{arm}_{seed}"
            if name.with_suffix(".json").exists():
                continue
            log, state = fit(arm, seed, pack, val)
            torch.save(state, name.with_suffix(".pt"))
            name.with_suffix(".json").write_text(json.dumps(log, indent=1))


def evaluate(split, runs, cuts):
    """The same whole tiles, matched pixels and nine-offset test for every arm.

    runs maps each arm to a function from inputs to scores, cuts holds one cutoff per arm.
    """
    data = recipe()[0]
    x, prev, y = tiles(data, split)
    raw = np.load(context.DATA/f"{split}_x.npy", mmap_mode="r")
    ids, (_, pairs, _) = spatial.geometry(raw)
    known, new = y != -1, (y != -1) & (prev == 0)
    center = np.zeros((SIZE, SIZE), bool)
    center[16:48, 16:48] = True
    # One tile per overlap group, so that no observation is counted twice.
    first = np.zeros(len(y), bool)
    first[np.unique(ids, return_index=True)[1]] = True
    once = first[:, None, None]
    maps, stats, out, draws = {k: f(x) for k, f in runs.items()}, data.load_stats(context.DATA), {}, {}
    cases = [(left, right, changed, c) for left, right, changed, c in pairs]
    for name, p in maps.items():
        p = p.astype(float)
        cut = cuts[name]
        fire, alert = new & (y == 1), p >= cut
        tp = int((alert & known & (y == 1)).sum())
        row = dict(threshold=cut, ap=source.ap(p[known], y[known] == 1), new_ap=source.ap(p[new], y[new] == 1),
                   outer_new_ap=source.ap(p[new & ~center], y[new & ~center] == 1),
                   f1=2*tp/int((alert & known).sum() + (known & (y == 1)).sum()),
                   new_recall=float(alert[fire].mean()), center_recall=float(alert[fire & center].mean()),
                   outer_recall=float(alert[fire & ~center].mean()), new_alerts=int((alert & new).sum()))
        k, f = known & once, new & once
        row["one_per_group"] = dict(tiles=int(first.sum()), ap=source.ap(p[k], y[k] == 1),
                                    new_ap=source.ap(p[f], y[f] == 1),
                                    center_recall=float(alert[fire & once & center].mean()),
                                    outer_recall=float(alert[fire & once & ~center].mean()))
        rows = matched_counts(cases, prev, y, p, cut)
        views = [[], [], []]
        for left, right, changed, c in cases:
            keep = changed & (prev[left] == 0) & (prev[right] == 0) & (y[left] != -1)
            a, b = p[left][keep], p[right][keep]
            for store, v in zip(views, (np.where(c[keep], a, b), np.where(c[keep], b, a), y[left][keep] == 1)):
                store.append(v)
        inner, outer, lit = map(np.concatenate, views)
        d = draws[name] = np.vstack(list(spatial.resample(rows[:, 1:4])))
        d = d[d[:, 0] > 0]
        row["matched"] = dict(positives=int(rows[:, 1].sum()), center_tp=int(rows[:, 2].sum()),
                              outer_tp=int(rows[:, 3].sum()), center_fp=int(rows[:, 4].sum()),
                              outer_fp=int(rows[:, 5].sum()), gap_ci=spatial.interval((d[:, 1]-d[:, 2])/d[:, 0]),
                              center_ap=source.ap(inner, lit), outer_ap=source.ap(outer, lit),
                              either_ap=source.ap(np.r_[inner, outer], np.r_[lit, lit]))
        # The same matched pixels when this arm may raise only as many new-fire alerts as its control.
        base = "tile" + name[len(name.split("_")[0]):]
        alerts = out[base]["new_alerts"] if name != base else row["new_alerts"]
        t = float(np.partition(p[new], -alerts)[-alerts])
        rows = matched_counts(cases, prev, y, p, t)
        d = np.vstack(list(spatial.resample(rows[:, 1:4])))
        d = d[d[:, 0] > 0]
        row["equal_alerts"] = dict(threshold=t, center_tp=int(rows[:, 2].sum()), outer_tp=int(rows[:, 3].sum()),
                                   gap_ci=spatial.interval((d[:, 1]-d[:, 2])/d[:, 0]))
        out[name] = row
        row["placement"] = context.placements(data, runs[name], stats, raw, y, prev, cut)
    for name in maps:
        base = "tile" + name[len(name.split("_")[0]):]
        if name == base:
            continue
        a, b = draws[base], draws[name]
        ok = a[:, 0] > 0
        out[name]["gap_change_ci"] = spatial.interval(((b[:, 1]-b[:, 2]) - (a[:, 1]-a[:, 2]))[ok]/a[ok, 0])
    return out


def cutoffs(maps, x, y):
    """The release rule: highest F1 on the selection tiles that share nothing with the assessment tiles."""
    selection, assess = partition(len(y))
    kept = separate(x, selection, assess)[0]
    source.require(len(kept) == 789, "Different screened tiles")
    return {k: float(best_f1_threshold(p[kept], y[kept])[0]) for k, p in maps.items()}


def networks(device="cuda"):
    import torch
    build, nets = recipe()[2], {}
    for arm in ARMS:
        nets[arm] = []
        for seed in SEEDS:
            net = build()
            net.load_state_dict(torch.load(RUNS/f"{arm}_{seed}.pt", map_location="cpu", weights_only=True))
            nets[arm].append(net.to(device).eval())
    return nets


def evaluate_all():
    data, nets = recipe()[0], networks()
    single = {f"{arm}_{seed}": [net] for arm in ARMS for seed, net in zip(SEEDS, nets[arm])}
    x, _, y = tiles(data, "val")
    raw = np.load(context.DATA/"val_x.npy", mmap_mode="r")
    result = dict(protocol=dict(arms=ARMS, seeds=SEEDS, epochs=EPOCHS, batch=BATCH, shift=SHIFT, crop=CROP),
                  runs=[json.loads((RUNS/f"{a}_{s}.json").read_text()) for a in ARMS for s in SEEDS],
                  weights={f"{a}_{s}": context.digest(RUNS/f"{a}_{s}.pt") for a in ARMS for s in SEEDS})
    for title, group in (("ensembles", nets), ("single", single)):
        runs = {k: partial(context.score, n, device="cuda", batch=64) for k, n in group.items()}
        cuts = cutoffs({k: f(x) for k, f in runs.items()}, raw, y)
        result[title] = {split: evaluate(split, runs, cuts) for split in ("val", "test")}
    return result


def load():
    d = json.loads(JSON.read_bytes())
    source.require(tuple(d["protocol"]["arms"]) == ARMS and len(d["runs"]) == len(ARMS)*len(SEEDS), "Incomplete runs")
    for split, n in (("test", 2691), ("val", 4160)):
        for m in (*d["ensembles"][split].values(), *d["single"][split].values()):
            source.require(m["matched"]["positives"] == n, "Different matched pixels")
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        import torch
        data = recipe()[0]
        t0 = time.time()
        pack, val = load_train(data, torch.device("cuda")), tiles(data, "val")
        print("load", time.time()-t0, torch.cuda.memory_allocated()/1e9)
        # The batched distance must agree with the released one.
        raw = np.load(context.DATA/"val_x.npy", mmap_mode="r")[:64, FIRE]
        d = distance(torch.from_numpy(np.array(raw) == 1).cuda()).cpu().numpy()
        print("distance equal", np.allclose(d, data.fire_distances(raw)))
        a, *_ = window("tile", *pack, torch.arange(8).cuda(), torch.Generator("cuda"))
        r = np.load(context.DATA/"train_x.npy", mmap_mode="r")[:8]
        ref = np.stack([context.prepare(data, data.load_stats(context.DATA), t) for t in r])
        print("input difference", np.abs(a.cpu().numpy()-ref).max())
        for arm in ARMS:
            fit(arm, 0, pack, val, epochs=1, steps=200)
        print(torch.cuda.max_memory_allocated()/1e9)
    if args.train:
        train_all()
    if args.evaluate:
        JSON.write_text(json.dumps(evaluate_all(), indent=1) + "\n", encoding="utf8", newline="\n")
        record = load()
        for split in ("val", "test"):
            for name, m in {**record["ensembles"][split], **record["single"][split]}.items():
                v, n = m["matched"], m["matched"]["positives"]
                print(split, name, f"AP {m['ap']:.4f} new {m['new_ap']:.4f} outer {m['outer_new_ap']:.4f} F1 {m['f1']:.4f}"
                      f" | matched {v['center_tp']/n:.2%} {v['outer_tp']/n:.2%} {np.round(100*np.array(v['gap_ci']), 2)}"
                      f" | equal {m['equal_alerts']['center_tp']/n:.2%} {m['equal_alerts']['outer_tp']/n:.2%}"
                      f" {np.round(100*np.array(m['equal_alerts']['gap_ci']), 2)}"
                      f" | AP by view {v['center_ap']:.4f} {v['outer_ap']:.4f} both {v['either_ap']:.4f}",
                      [round(100*q["tp"]/m["placement"]["positives"], 1) for q in m["placement"]["offsets"]])
