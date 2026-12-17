"""H11 weight sweep with the H10 hybrid as the 0.25 arm."""
from dataclasses import replace
import json
from pathlib import Path
from . import wsts_h10 as h10
from src.wsts_ranking import RankLoss

OUT = Path("runs/wsts_h11")
WEIGHTS = ("0.05","0.10","0.25","0.50")


def checkpoint(key,mode):
    if mode=="0.25":
        return h10.OUT/key/"hybrid"
    return OUT/key/mode


def run(data,val,key,seed,interval):
    train = h10.prepare(data)
    control = json.loads((h10.STANDARD/key/"complete.json").read_text())
    ref = json.loads((checkpoint(key,"0.25")/"complete.json").read_text())
    cfg = replace(h10.RECIPES["dropout"],steps=4*interval,interval=interval,patience=4)
    assert control["stopped"]==ref["stopped"]==cfg.steps
    result = {"standard":control}
    for mode in WEIGHTS:
        dest = checkpoint(key,mode)
        marker = dest/"complete.json"
        if marker.exists():
            row = json.loads(marker.read_text())
        else:
            assert mode!="0.25"
            objective = RankLoss("hybrid",seed,rank_weight=float(mode))
            row = h10.fit(train,val,seed,cfg,dest,factory=h10.BandGraph,objective=objective)
            row.update(empty_batches=objective.empty,warning=h10.divergence(row),rank_weight=float(mode))
            marker.write_text(json.dumps(row,indent=2,allow_nan=False))
        assert row["stopped"]==cfg.steps and row["empty_batches"]==ref["empty_batches"]
        result[mode] = row
    return result


if __name__=="__main__":
    h10.main(run,OUT)
