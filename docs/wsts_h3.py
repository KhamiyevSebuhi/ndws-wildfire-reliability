"""Train only the H3 age weights and residual gate on matched folds and full training pools."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import torch
from src.models.age_graph import AgeGraph
from .wsts_h1_history import training, OOF, prepare, event_folds
from .wsts_hybrid_oof import load, DATA, WIND, fit, RECIPES
from .wsts_graph_replication import folder
from .wsts_798_duration import divergence

OUT = Path("runs/wsts_h3")
ARMS = ("age","shuffle")


def init(root,arm):
    model = AgeGraph(shuffle=arm=="shuffle")
    state = torch.load(root/"best.pt",map_location="cpu",weights_only=True)
    missing,extra = model.load_state_dict(state,strict=False)
    assert set(missing)=={"gain.weight","gain.bias","age_logits"} and not extra
    return model


def trial(train,val,seed,root,key,arm):
    dest = OUT/key/arm
    marker = dest/"complete.json"
    if marker.exists():
        return json.loads(marker.read_text())
    interval = round(42*len(train[0].dataset)/566)
    cfg = replace(RECIPES["dropout"],dropout=0.,interval=interval,steps=4*interval)
    row = fit(train,val,seed,cfg,dest,factory=lambda:init(root,arm))
    row["warning"] = divergence(row)
    saved = torch.load(dest/"best.pt",map_location="cpu",weights_only=True)
    row["weights"] = (4*saved["age_logits"].softmax(0)).tolist()
    marker.write_text(json.dumps(row,indent=2,allow_nan=False))
    return row


def main():
    data = training()
    ids = data[2]
    validation = load(DATA,(2018,),12,WIND)
    assert set(ids).isdisjoint(validation[2])
    val = prepare(validation)
    report = {}
    for i,held in enumerate(event_folds(ids)):
        key = f"fold_{i}"
        root = OOF/key
        assert json.loads((root/"events.json").read_text())==dict(
            held=sorted(set(ids[held].tolist())),train=sorted(set(ids[~held].tolist())))
        train = prepare(tuple(a[~held] for a in data))
        report[key] = {arm:trial(train,val,48,root,key,arm) for arm in ARMS}
    (OUT/"fold_training.json").write_text(json.dumps(report,indent=2))
    train = prepare(data)
    for seed in range(42,48):
        key = f"seed_{seed}"
        report[key] = {arm:trial(train,val,seed,folder("bands",seed),key,arm) for arm in ARMS}
        (OUT/"training.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
