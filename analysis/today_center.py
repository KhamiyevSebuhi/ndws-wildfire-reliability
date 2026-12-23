"""Windows that a team could cut without tomorrow's mask: centered on today's visible fire.

Added after offcenter.py. The networks are frozen. "today" moves the 64x64 window so that the
centroid of today's fire pixels lies at its center and fills new cells as shift_training does.
"today32" cuts a 32x32 window around the centroid and moves it back inside the tile where needed,
so it holds no filled cells. Tiles without visible fire today stay out, because there is nothing to center on.
"original" scores the same tiles unchanged.
"""

import argparse
import json

import numpy as np

from . import context_control as context
from . import offcenter as off
from . import official_test as source
from . import spatial_study as spatial

JSON = spatial.cs.OUT / "today_center.json"


def centers(prev):
    """Row and column of the centroid of today's fire in every tile."""
    lit = prev == 1
    count, cells = lit.sum((1, 2)), np.arange(64)
    return (np.rint((lit.sum(2)*cells).sum(1)/count).astype(int), np.rint((lit.sum(1)*cells).sum(1)/count).astype(int))


def run():
    data, out = off.unet.recipe()[0], {}
    for split in ("test", "val"):
        x, prev, y = off.unet.tiles(data, split)
        group = np.asarray(spatial.geometry(np.load(context.DATA/f"{split}_x.npy", mmap_mode="r"))[0])
        keep = (prev == 1).any((1, 2))
        x, prev, y, group = x[keep], prev[keep], y[keep], group[keep]
        n, (r, c) = np.arange(len(y)), centers(prev)
        burns = y[n, r, c]
        out[split] = dict(tiles=len(y), centroid_burns=float((burns == 1).sum()/(burns != -1).sum()))
        inputs = dict(original=(x, prev, y), today=off.cut(x, prev, y, 64, n, r-31, c-31),
                      today32=off.cut(x, prev, y, 32, n, np.clip(r-15, 0, 32), np.clip(c-15, 0, 32)))
        for kind in off.KINDS:
            nets, row = off.networks(kind), out[split].setdefault(kind, {})
            for name, (a, p, t) in inputs.items():
                scores = {k: context.score(v, a.astype(np.float32), device="cuda", batch=64) for k, v in nets.items()}
                row[name] = off.compare(scores, p, t, group)
                near = a[:, 12]
                row[name]["distance"] = dict(ap=source.ap(near[t != -1], t[t != -1] == 1),
                                             new_ap=source.ap(near[(t != -1) & (p == 0)], t[(t != -1) & (p == 0)] == 1))
                print(split, kind, name, json.dumps(row[name]), flush=True)
    return out


def load():
    d = json.loads(JSON.read_bytes())
    for row in d.values():
        source.require(all(row["unet"][k]["fires"] == row["segformer"][k]["fires"] for k in row["unet"]), "Different windows")
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    if parser.parse_args().run:
        JSON.write_text(json.dumps(run(), indent=1) + "\n", encoding="utf8", newline="\n")
    print(json.dumps(load(), indent=1))
