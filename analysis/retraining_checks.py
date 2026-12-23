"""What the retrained networks lose, and whether the lost score is positional.

All checks were added after the first evaluation of shift_training and select nothing.
  equal    every new fire of the split, at the number of new-fire alerts of the full-tile arm
  views    AP on the matched pixels in each view, with whole-pair intervals for the change
  prior    the training fire map is given back to each arm. Two weights and an intercept
           are fitted by logistic regression on the 789 screened validation tiles.
  repeat   zero padding is replaced by repeated edges, as in padding_control. A network that
           never used the frame should not suffer from this change.
For the two released ensembles, "pairs" drops the ten largest matched pairs and "calibrated"
averages the scaled scores of the same clear-today test pixels in both views.
"exposure" is the exact training fire rate per window position over all random offsets.
"""

import argparse
import json
from functools import partial

import numpy as np

from . import context_control as context
from . import official_test as source
from . import shift_training as training
from . import spatial_study as spatial
from .overlap import matched_counts, separate
from .position_prior import frequency
from .reliability import partition

JSON = spatial.cs.OUT / "retraining_checks.json"
DRAWS = 2000


def logit(p):
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.log(p/(1-p))


def fit_prior(p, prior, y):
    """Newton steps for the weights of the network logit, the position logit and an intercept."""
    known = y != -1
    a = np.column_stack([logit(p[known]), np.broadcast_to(logit(prior), y.shape)[known], np.ones(known.sum())])
    t, w = y[known] == 1, np.array([1., 0., 0.])
    for _ in range(100):
        q = 1/(1+np.exp(-a @ w))
        step = np.linalg.solve((a*(q*(1-q))[:, None]).T @ a, a.T @ (t-q))
        w += step*min(1, 1/np.abs(step).max())
        if np.abs(step).max() < 1e-8:
            return w
    raise RuntimeError("No convergence")


def matched(cases, prev, y):
    """Indices of the clear-today pixels in the central and the outer view, with label and pair."""
    grid = np.arange(y.size).reshape(y.shape)
    out = []
    for k, (left, right, changed, c) in enumerate(cases):
        keep = changed & (prev[left] == 0) & (prev[right] == 0) & (y[left] != -1)
        a, b = grid[left][keep], grid[right][keep]
        out.append(np.stack([np.where(c[keep], a, b), np.where(c[keep], b, a), y[left][keep] == 1, np.full(keep.sum(), k)]))
    center, outer, lit, pair = np.hstack(out)
    return center, outer, lit.astype(bool), pair


def resampled_ap(p, lit, pair, n):
    """AP after drawing whole pairs, with the same draws for every arm and view."""
    order = np.argsort(-p, kind="stable")
    p, lit, pair = p[order], lit[order], pair[order]
    last = np.r_[p[1:] != p[:-1], True]
    rng, out = np.random.default_rng(spatial.SEED), []
    for _ in range(DRAWS):
        w = np.bincount(rng.integers(n, size=n), minlength=n)[pair]
        total, tp = np.cumsum(w)[last], np.cumsum(w*lit)[last]
        ok = total > 0
        out.append((np.diff(tp[ok], prepend=0)*tp[ok]/total[ok]).sum()/max(tp[-1], 1))
    return np.array(out)


def ranks(p, y, new, center, outer, lit):
    known = y != -1
    return dict(ap=source.ap(p[known], y[known] == 1), new_ap=source.ap(p[new], y[new] == 1),
                center_ap=source.ap(p.ravel()[center], lit), outer_ap=source.ap(p.ravel()[outer], lit))


def exposure():
    """How strongly each training scheme still favors positions inside the window."""
    y = np.load(context.DATA/"train_y.npy", mmap_mode="r")
    known, fire = np.zeros((64, 64)), np.zeros((64, 64))
    for i in range(0, len(y), 2048):
        t = np.array(y[i:i+2048])
        known += (t != -1).sum(0)
        fire += (t == 1).sum(0)
    out = {}
    for arm, size, starts in (("tile", 64, [0]), ("shift", 64, range(-training.SHIFT, training.SHIFT+1)),
                              ("crop", training.CROP, range(64-training.CROP+1))):
        side = np.zeros((size, 64))                 # windows that place this tile cell at this window cell
        for a in starts:
            for r in range(size):
                if 0 <= r+a < 64:
                    side[r, r+a] += 1
        rate = (side @ fire @ side.T)/(side @ known @ side.T)
        out[arm] = dict(highest=float(rate.max()), lowest=float(rate.min()), ratio=float(rate.max()/rate.min()),
                        labelled_share=float((side.sum()/len(starts)/64)**2))
    return out


def retrained(nets=None, saved=None):
    import torch
    data, nets = training.recipe()[0], nets or training.networks()
    y_train = np.load(context.DATA/"train_y.npy", mmap_mode="r")
    prior = frequency(np.array(y_train))
    val = training.tiles(data, "val")
    raw = np.load(context.DATA/"val_x.npy", mmap_mode="r")
    kept = separate(raw, *partition(len(raw)))[0]
    source.require(len(kept) == 789, "Different screened tiles")
    saved, out, weights = saved or training.load()["ensembles"], {}, {}
    inside = np.zeros((64, 64), bool)
    inside[16:48, 16:48] = True
    for split in ("val", "test"):
        x, prev, y = val if split == "val" else training.tiles(data, "test")
        _, (_, pairs, _) = spatial.geometry(np.load(context.DATA/f"{split}_x.npy", mmap_mode="r"))
        center, outer, lit, pair = matched(list(pairs), prev, y)
        new = (y != -1) & (prev == 0)
        fire, draws, out[split] = new & (y == 1), {}, {}
        alerts = saved[split]["tile"]["new_alerts"]
        for arm in training.ARMS:
            run = partial(context.score, nets[arm], device="cuda", batch=64)
            p = run(x).astype(float)
            if split == "val":
                weights[arm] = fit_prior(p[kept], prior, y[kept])
            row = out[split][arm] = dict(scores=ranks(p, y, new, center, outer, lit))
            t = float(np.partition(p[new], -alerts)[-alerts])
            hit = p >= t
            flat = hit.ravel()
            a, b = flat[center] & lit, flat[outer] & lit
            row["equal"] = dict(alerts=int((hit & new).sum()), hits=int((hit & fire).sum()), positives=int(fire.sum()),
                                center_hits=int((hit & fire & inside).sum()), center_positives=int((fire & inside).sum()),
                                matched_alerts=int(flat[center].sum() + flat[outer].sum()),
                                either_view=int((a | b).sum()), one_view=int((a ^ b).sum()))
            draws[arm] = [resampled_ap(p.ravel()[k], lit, pair, pair.max()+1) for k in (center, outer)]
            if arm != "tile":
                row["ap_change_ci"] = {k: spatial.interval(draws[arm][i]-draws["tile"][i])
                                       for i, k in enumerate(("center", "outer"))}
            w = weights[arm]
            row["prior"] = dict(weights=w.tolist(), **ranks(w[0]*logit(p)+w[1]*logit(prior), y, new, center, outer, lit))
            padded = [m for net in nets[arm] for m in net.modules() if isinstance(m, torch.nn.Conv2d) and any(m.padding)]
            for m in padded:
                m.padding_mode = "replicate"
            row["repeat"] = ranks(run(x).astype(float), y, new, center, outer, lit)
            for m in padded:
                m.padding_mode = "zeros"
    return out


def released():
    out = {}
    raw = np.load(context.DATA/"test_x.npy", mmap_mode="r")
    y, prev = np.load(context.DATA/"test_y.npy"), np.array(raw[:, context.FIRE])
    _, (_, pairs, _) = spatial.geometry(raw)
    pairs = list(pairs)
    center, outer, lit, _ = matched(pairs, prev, y)
    for model in (source.UNET, source.TRIO):
        if model == source.UNET:
            release, nets = context.network(context.PACKAGE, "cuda")
            run = partial(context.score, nets, device="cuda")
        else:
            release, nets = context.ensemble(context.ENSEMBLE, "cuda")
            run = partial(context.score, nets, device="cuda", batch=32, mixed=False)
        stats, fit = release.load_stats(context.DATA), source.load()["models"][model]["fit"]
        p = run(np.stack([context.prepare(release, stats, t) for t in raw])).astype(float)
        rows = matched_counts(pairs, prev, y, p, fit["threshold"])[:, 1:4]
        rows = rows[rows[:, 0] > 0]
        rest = rows[np.argsort(-rows[:, 0], kind="stable")[10:]].sum(0)
        gap = rows[:, 1]-rows[:, 2]
        scaled = 1/(1+np.exp(-(fit["slope"]*logit(p.ravel())+fit["intercept"])))
        out[model] = dict(pairs=dict(total=len(rows), positive=int((gap > 0).sum()), reversed=int((gap < 0).sum()),
                                     gap_without_top_ten=float((rest[1]-rest[2])/rest[0])),
                          calibrated=dict(pixels=len(lit), observed=float(lit.mean()),
                                          center=float(scaled[center].mean()), outer=float(scaled[outer].mean())))
    return out


def load():
    d = json.loads(JSON.read_bytes())
    ref = training.load()["ensembles"]
    for split, arms in d["retrained"].items():
        for arm, row in arms.items():
            source.require(abs(row["scores"]["ap"]-ref[split][arm]["ap"]) < 1e-3
                           and abs(row["scores"]["center_ap"]-ref[split][arm]["matched"]["center_ap"]) < 2e-3,
                           "Scores differ from shift_training")
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    if parser.parse_args().run:
        JSON.write_text(json.dumps(dict(exposure=exposure(), retrained=retrained(), released=released()), indent=1) + "\n",
                        encoding="utf8", newline="\n")
    print(json.dumps(load(), indent=1))
