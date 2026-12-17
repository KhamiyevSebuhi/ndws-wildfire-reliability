"""H14 add only encoder BlurPool to four matched ranking recipes."""
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import sys

from src.missing_observations import BlockRankingWindows
from src.spatial_shift import BlurGraph
from src.wsts_ranking import RankLoss, DistanceRankLoss
from . import wsts_h13 as h13

h10 = h13.h10
OUT = Path("runs/wsts_h14")
PARENTS = {"14.1":"hybrid", "14.2":"distance", "14.3":"13.2", "14.4":"13.3"}


def checkpoint(key, mode):
    if mode in PARENTS:
        return OUT/mode/key
    return h13.checkpoint(key, mode)


def run(mode, data, val, key, seed, interval):
    parent = PARENTS[mode]
    dest = checkpoint(key,mode)
    marker = dest/"complete.json"
    if marker.exists():
        return json.loads(marker.read_text())
    ref = json.loads((checkpoint(key,parent)/"complete.json").read_text())
    cfg = replace(h10.RECIPES["dropout"],steps=4*interval,interval=interval,patience=4)
    if parent=="13.3":
        cfg = replace(cfg,decay=.001)
    objective = RankLoss("hybrid",seed) if parent=="hybrid" else DistanceRankLoss(seed)
    train = h10.prepare(data)
    windows = None
    if parent in h13.PARENTS:
        assert cfg.decay == ref["decay"]
        windows = BlockRankingWindows(train[0].dataset,seed)
    row = h10.fit(train,val,seed,cfg,dest,factory=BlurGraph,objective=objective,
                  training_dataset=windows)
    assert row["stopped"]==ref["stopped"]==cfg.steps
    assert objective.empty==ref["empty_batches"]
    if parent!="hybrid":
        assert objective.counts==ref["band_batches"]
        row["band_batches"] = objective.counts
    row.update(parent=parent,decay=cfg.decay,warning=h10.divergence(row),
               empty_batches=objective.empty)
    if windows is not None:
        for k in ("draws","attempts","changed","empty"):
            row[k] = getattr(windows,k)
            assert row[k]==ref[k]
    marker.write_text(json.dumps(row,indent=2,allow_nan=False))
    return row


if __name__=="__main__":
    for mode in sys.argv[1:] or PARENTS:
        h10.main(partial(run,mode),OUT/mode)
