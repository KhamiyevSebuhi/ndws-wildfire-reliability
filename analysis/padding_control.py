"""Is zero padding the cue that tells the frozen ensembles where the frame ends?

Every convolution of both released ensembles pads its input with zeros. Here the
padding repeats the nearest cell or mirrors the interior instead. Weights, inputs and
tile size stay the same, so no wider canvas is needed. The matched pixels and the
cutoff are those of spatial_study. A second cutoff keeps the number of new-fire alerts.
"""

import argparse
import json
from functools import partial

import numpy as np

from . import context_control as context
from . import official_test as source
from . import spatial_study as spatial
from .overlap import matched_counts

JSON = spatial.cs.OUT / "padding_control.json"
MODES = ("zeros", "replicate", "reflect")


def build(split, model):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = np.load(context.DATA/f"{split}_x.npy", mmap_mode="r")
    y, prev = np.load(context.DATA/f"{split}_y.npy"), np.array(x[:, context.FIRE])
    _, (_, pairs, _) = spatial.geometry(x)
    if model == source.UNET:
        release, nets = context.network(context.PACKAGE, device)
        run = partial(context.score, nets, device=device)
    else:
        release, nets = context.ensemble(context.ENSEMBLE, device)
        run = partial(context.score, nets, device=device, batch=32, mixed=False)
    padded = [m for net in nets for m in net.modules() if isinstance(m, torch.nn.Conv2d) and any(m.padding)]
    stats = release.load_stats(context.DATA)
    tiles = np.stack([context.prepare(release, stats, t) for t in x])
    known, new = y != -1, (y != -1) & (prev == 0)
    cut = source.load()["models"][model]["fit"]["threshold"]
    out, base, alerts = {}, None, None
    for mode in MODES:
        for m in padded:
            m.padding_mode = mode
        p = run(tiles).astype(float)
        alerts = alerts or int((p[new] >= cut).sum())
        row = dict(ap=source.ap(p[known], y[known] == 1), new_ap=source.ap(p[new], y[new] == 1))
        for title, t in (("fixed_cutoff", cut), ("equal_alerts", float(np.partition(p[new], -alerts)[-alerts]))):
            rows = matched_counts(pairs, prev, y, p, t)
            d = np.vstack(list(spatial.resample(rows[:, 1:4])))
            base = d if base is None else base
            ok = d[:, 0] > 0
            gap, start = (d[:, 1]-d[:, 2])[ok]/d[ok, 0], (base[:, 1]-base[:, 2])[ok]/base[ok, 0]
            row[title] = dict(cutoff=t, center_tp=int(rows[:, 2].sum()), outer_tp=int(rows[:, 3].sum()),
                              gap_ci=spatial.interval(gap), change_ci=spatial.interval(gap-start))
        out[mode] = row
    return dict(layers=len(padded), positives=int(rows[:, 1].sum()), alerts=alerts, modes=out)


def load():
    data = json.loads(JSON.read_bytes())
    for model in (source.UNET, source.TRIO):
        d, ref = data[model]["test"], context.load(model)["test"]
        m = d["modes"]["zeros"]
        source.require(d["positives"] == ref["positives"] and abs(m["ap"]-ref["ap"]) < 1e-4
                       and abs(m["fixed_cutoff"]["center_tp"]-ref["conditions"]["released"]["center_tp"]) <= 3,
                       "Zero padding must reproduce the released view")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    if parser.parse_args().run:
        result = {m: {s: build(s, m) for s in ("val", "test")} for m in (source.UNET, source.TRIO)}
        JSON.write_text(json.dumps(result, indent=1) + "\n", encoding="utf8", newline="\n")
    for model, splits in load().items():
        for split, d in splits.items():
            for mode, m in d["modes"].items():
                print(model, split, mode, f"AP {m['ap']:.4f} new {m['new_ap']:.4f}", *(
                    f"| {k} {v['center_tp']/d['positives']:.2%} {v['outer_tp']/d['positives']:.2%} "
                    f"gap {np.round(100*np.array(v['gap_ci']), 2)} change {np.round(100*np.array(v['change_ci']), 2)}"
                    for k, v in m.items() if isinstance(v, dict)))
