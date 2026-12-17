"""H13 add H7 block deletion independently to three ranking recipes."""
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import sys
from src.missing_observations import BlockRankingWindows
from src.wsts_ranking import RankLoss, DistanceRankLoss
from . import wsts_h12_sweep as sweep

h10 = sweep.h10
OUT = Path("runs/wsts_h13")
PARENTS = {"13.1":"hybrid", "13.2":"distance", "13.3":"12.2"}


def checkpoint(key, mode):
    if mode in PARENTS:
        return OUT/mode/key
    return sweep.checkpoint(key, mode)


def run(mode, data, val, key, seed, interval):
    parent = PARENTS[mode]
    dest = checkpoint(key,mode)
    marker = dest/"complete.json"
    if marker.exists():
        return json.loads(marker.read_text())
    cfg = replace(h10.RECIPES["dropout"],steps=4*interval,interval=interval,patience=4)
    if parent=="12.2":
        cfg = replace(cfg,decay=.001)
    objective = RankLoss("hybrid",seed) if parent=="hybrid" else DistanceRankLoss(seed)
    train = h10.prepare(data)
    windows = BlockRankingWindows(train[0].dataset,seed)
    row = h10.fit(train,val,seed,cfg,dest,factory=h10.BandGraph,objective=objective,
                  training_dataset=windows)
    ref = json.loads((checkpoint(key,parent)/"complete.json").read_text())
    assert row["stopped"]==ref["stopped"]==cfg.steps
    if parent=="hybrid":
        assert objective.empty==ref["empty_batches"]
    else:
        assert objective.counts==ref["band_batches"]
        row["band_batches"] = objective.counts
    row.update(parent=parent,decay=cfg.decay,warning=h10.divergence(row),
               empty_batches=objective.empty,draws=windows.draws,attempts=windows.attempts,
               changed=windows.changed,empty=windows.empty)
    assert windows.draws==8*cfg.steps
    h7 = json.loads((Path("runs/wsts_h7")/key/"block"/"complete.json").read_text())
    assert all(row[k]==h7[k] for k in ("draws","attempts","changed","empty"))
    marker.write_text(json.dumps(row,indent=2,allow_nan=False))
    return row


if __name__=="__main__":
    for mode in sys.argv[1:] or PARENTS:
        h10.main(partial(run,mode),OUT/mode)
