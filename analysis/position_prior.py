"""How much of the NDWS label can be predicted from the position in the tile alone?

The only fitted object is the fire frequency per pixel position on the training
split. Every test tile receives that same 64x64 map, without looking at its inputs.
Also searches for translated copies of tiles between the three official splits.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import official_test as source
from .calibration_study import OUT
from .inputs import ROOT
from .overlap import translated_pairs

JSON = OUT / "position_prior.json"
DATA = ROOT.parent / "ndws-wildfire-reliability/data/processed"
FIRE = 11
SPLITS = (("train", "test"), ("val", "test"), ("train", "val"))


def frequency(y, prev=None):
    """Positive fraction per position, over observed targets (clear today if prev is given)."""
    known = y != -1
    if prev is not None:
        known &= prev == 0
    return ((y == 1) & known).sum(0) / np.maximum(known.sum(0), 1)


def recall(p, fire, share=.01):
    """Recall with a fixed number of alerts. Ties at the boundary share the remaining slots."""
    k = int(share*len(p))
    cut = np.partition(p, -k)[-k]
    above, tied = p > cut, p == cut
    return float((fire[above].sum() + fire[tied].sum()*(k-above.sum())/tied.sum())/fire.sum())


def links(job):
    data, a, b = job
    x, z = (np.load(Path(data) / f"{s}_x.npy", mmap_mode="r") for s in (a, b))
    return f"{a}-{b}", sum(1 for _ in translated_pairs(x, z))


def build(data=DATA):
    result = dict(split="NDWS official test", center={}, models={})
    y = {s: np.load(data / f"{s}_y.npy") for s in ("train", "val", "test")}
    prev = {s: np.array(np.load(data / f"{s}_x.npy", mmap_mode="r")[:, FIRE]) for s in ("train", "test")}
    for s, t in y.items():
        lit = (t == 1).any((1, 2))
        result["center"][s] = dict(tiles=len(t), tiles_with_fire=int(lit.sum()),
                                   center_fire=int((t[:, 31, 31] == 1).sum()))
    groups = source.populations(prev["test"], y["test"])
    for name, args in (("all_targets", (y["train"],)), ("new_fire", (y["train"], prev["train"]))):
        scores = np.broadcast_to(frequency(*args), y["test"].shape)
        result["models"][name] = {}
        for g, m in groups.items():
            support = [int(m.sum()), int((y["test"][m] == 1).sum())]
            source.require(tuple(support) == source.SUPPORT[g], f"Different test population {g}")
            result["models"][name][g] = source.ap(scores[m], y["test"][m] == 1)
        known = y["test"] != -1
        result["models"][name]["recall_1pct"] = recall(scores[known], y["test"][known] == 1)
    with ProcessPoolExecutor(3) as pool:
        result["cross_split_links"] = dict(pool.map(links, [(str(data), *s) for s in SPLITS]))
    return result


def load(path=JSON):
    d = json.loads(path.read_bytes())
    source.require(set(d["models"]) == {"all_targets", "new_fire"}
                   and all(set(m) == set(source.SUPPORT) | {"recall_1pct"} and all(0 < v < 1 for v in m.values())
                           for m in d["models"].values()), "Incomplete position record")
    source.require(set(d["cross_split_links"]) == {"-".join(s) for s in SPLITS}, "Missing split pair")
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Recompute from the processed arrays")
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    if args.run:
        JSON.write_text(json.dumps(build(args.data), indent=2) + "\n", encoding="utf8", newline="\n")
    print(json.dumps(load(), indent=2))


if __name__ == "__main__":
    main()
