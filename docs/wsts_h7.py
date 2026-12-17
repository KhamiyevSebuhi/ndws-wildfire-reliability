"""H7 train three separate missing-observation arms, use clean validation only."""
from dataclasses import replace
from pathlib import Path
import json
from src.missing_observations import MODES,MaskedWindows
from .wsts_h6 import (STANDARD, OOF, training, event_folds, BandGraph,load,
                       DATA, WIND, prepare, RECIPES, fit, divergence)

OUT = Path("runs/wsts_h7")


def trial(train,val,key,seed,interval,mode):
    dest = OUT/key/mode
    marker = dest/"complete.json"
    if marker.exists():
        return json.loads(marker.read_text())
    cfg = replace(RECIPES["dropout"],steps=4*interval,interval=interval,patience=4)
    masked = MaskedWindows(train[0].dataset,mode,seed)
    row = fit(train,val,seed,cfg,dest,factory=BandGraph,training_dataset=masked)
    assert row["stopped"]==cfg.steps and masked.draws==8*cfg.steps
    row.update(warning=divergence(row),draws=masked.draws,attempts=masked.attempts,
               changed=masked.changed,empty=masked.empty)
    marker.write_text(json.dumps(row,indent=2,allow_nan=False))
    return row


def run(data,val,key,seed,interval):
    train = prepare(data)
    control = json.loads((STANDARD/key/"complete.json").read_text())
    assert control["stopped"]==4*interval
    result = {"standard":control}
    for arm in MODES:
        result[arm] = trial(train,val,key,seed,interval,arm)
    assert len({result[k]["attempts"] for k in MODES})==1
    return result


def main():
    data = training()
    ids = data[2]
    validation = load(DATA,(2018,),12,WIND)
    assert set(ids).isdisjoint(validation[2])
    val = prepare(validation)
    report = {}
    for i,held in enumerate(event_folds(ids)):
        key = f"fold_{i}"
        assert json.loads((OOF/key/"events.json").read_text())==dict(
            held=sorted(set(ids[held].tolist())),train=sorted(set(ids[~held].tolist())))
        report[key] = run(tuple(a[~held] for a in data),val,key,48,round(170*(~held).mean()))
        (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    for seed in range(42,48):
        key = f"seed_{seed}"
        report[key] = run(data,val,key,seed,170)
        (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
