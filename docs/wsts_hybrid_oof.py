"""Generate out-of-event scores from the 566-window band training pool."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import torch
from .wsts_band_regularization_cv import event_folds
from .wsts_v1_regularization import (SOURCE_SETS, EXPANSION_SET, DATA, WIND,
    load, prepare, fit, RECIPES, DEVICE)
from .wsts_v1_regularization_eval import predict
from src.models.band_graph import BandGraph

OUT = Path("runs/wsts_hybrid")


def main():
    parts = [load(*spec) for spec in (*SOURCE_SETS,EXPANSION_SET)]
    data = tuple(np.concatenate(a) for a in zip(*parts))
    del parts
    x,y,ids = data
    assert len(y)==566 and len(set(ids))==95
    validation = load(DATA,(2018,),12,WIND)
    assert set(ids).isdisjoint(validation[2])
    val = prepare(validation)
    scores = np.full_like(y,np.nan,dtype=np.float32)
    fold = np.full(len(y),-1,dtype=int)
    for i,held in enumerate(event_folds(ids)):
        assert (fold[held]==-1).all()
        fold[held] = i
        train = prepare(tuple(a[~held] for a in data))
        test = prepare(tuple(a[held] for a in data))
        interval = round(170*(~held).mean())
        cfg = replace(RECIPES["dropout"],interval=interval,steps=4*interval)
        dest = OUT/f"fold_{i}"
        marker = dest/"events.json"
        split = dict(train=sorted(set(ids[~held].tolist())),held=sorted(set(ids[held].tolist())))
        if marker.exists():
            assert json.loads(marker.read_text())==split
        else:
            fit(train,val,48,cfg,dest,factory=BandGraph)
            marker.write_text(json.dumps(split,indent=2))
        model = BandGraph().to(DEVICE)
        model.load_state_dict(torch.load(dest/"best.pt",map_location="cpu",weights_only=True))
        scores[held] = predict(model,test[0],DEVICE,torch.cuda.is_bf16_supported())
        print(i,len(split["held"]),int(held.sum()),flush=True)
    assert (fold>=0).all() and np.isfinite(scores).all()
    np.savez(OUT/"oof.npz",scores=scores,proximity=x[:,1],y=y,mask=prepare(data)[2],ids=ids,fold=fold)


if __name__=="__main__":
    main()
