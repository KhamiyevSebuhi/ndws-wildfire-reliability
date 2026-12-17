"""Hold each training event out once. Checkpoint selection uses 2018 only."""
import json
from dataclasses import replace
import numpy as np
import torch
from .wsts_band_regularization import OUT, CONFIGS, EXP, expanded_data, run, BandGraph, divergence
from .wsts_v1_regularization_eval import prepare, DEVICE, predict, rank_metrics


def event_folds(ids):
    events = np.unique(ids)
    rng = np.random.default_rng(2026)
    groups = [[],[],[]]
    for year in sorted(set(e[:4] for e in events)):
        bucket = [e for e in events if e.startswith(year)]
        for fold,subset in zip(groups,np.array_split(rng.permutation(bucket),3)):
            fold.extend(subset.tolist())
    for group in groups:
        mask = np.isin(ids,group)
        assert not set(ids[mask]).intersection(ids[~mask])
        yield mask


def score(s,y,mask):
    return rank_metrics(s,y,mask,np.random.default_rng(42).permutation(int(mask.sum())))


def main():
    candidate = json.loads((OUT/"candidate.json").read_text())
    exp = json.loads((EXP/"training.json").read_text())["variants"]
    data,full,val = expanded_data(exp)
    _,y,mask = full
    keys = ("control",candidate)
    scores = {k:np.full(y.shape,np.nan,dtype=np.float32) for k in keys}
    counts = np.zeros(len(y),dtype=int)
    results = {}
    for n,held in enumerate(event_folds(data[2])):
        counts += held
        train = prepare(tuple(a[~held] for a in data))
        test = prepare(tuple(a[held] for a in data))
        interval = round(240*int((~held).sum())/len(y))
        record = dict(held=sorted(set(data[2][held].tolist())),windows=int(held.sum()))
        for k in keys:
            cfg = replace(CONFIGS[k],interval=interval,steps=4*interval)
            dest = OUT/"folds"/str(n)/k
            row = run(train,val,cfg,48,dest)
            model = BandGraph().to(DEVICE)
            model.load_state_dict(torch.load(dest/"best.pt",map_location="cpu",weights_only=True))
            s = predict(model,test[0],DEVICE,torch.cuda.is_bf16_supported())
            scores[k][held] = s
            record[k] = dict(metrics=score(s,y[held],mask[held]),selected=row["selected"],
                             stopped=row["stopped"],flag=divergence(row))
            print(n,k,record[k],flush=True)
        results[n] = record
    assert np.all(counts==1)
    results["pooled"] = {}
    for k,s in scores.items():
        assert np.isfinite(s).all()
        results["pooled"][k] = score(s,y,mask)
    print(results["pooled"],flush=True)
    (OUT/"folds.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
