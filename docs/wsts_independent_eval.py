"""Fixed new-event validation of four previously selected WSTS models."""
import json
import hashlib
import time
import sys
from pathlib import Path
import numpy as np
import torch
from .wsts_independent_fetch import PLAN, DATA, OUT
from .wsts_temporal_pilot import load_windows
from .wsts_h14 import checkpoint, BlurGraph
from .wsts_h7_eval import prepare, stats, predict, DEVICE, folder, BandGraph, ap
from src.evaluate_spread import top_one_percent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def weights(model,seed):
    root = folder("bands",seed) if model=="archive" else checkpoint(f"seed_{seed}",model)
    return root/"best.pt"


def paired_ap(scores,y,mask,idx,draws):
    # At each unique positive threshold, compute event contributions to exact AP.
    thresholds = np.unique(-scores[mask & (y==1)])
    hits,counts = [],[]
    for i in range(draws.shape[1]):
        h = idx==i
        vals = -scores[h][mask[h]]
        pos = vals[y[h][mask[h]]==1]
        counts.append(np.searchsorted(np.sort(vals),thresholds,side="right"))
        hits.append(np.searchsorted(np.sort(pos),thresholds,side="right"))
    counts,hits = np.array(counts,float),np.array(hits,float)
    freq = np.diff(hits,axis=1,prepend=0)
    numer = np.zeros(len(draws))
    denom = draws @ hits[:,-1]
    for j in range(0,len(thresholds),1024):
        sl = slice(j,j+1024)
        numer += ((draws@freq[:,sl])*(draws@hits[:,sl])/np.maximum(1,draws@counts[:,sl])).sum(axis=1)
    return numer/np.where(denom>0,denom,np.nan)


def evaluate(plan):
    keys = set(plan["tasks"])
    assert not ({k[5:] for k in keys} & set(plan["prior_ids"]))
    assert keys=={p.stem for p in DATA.glob("2020_fire_*.npz")}
    for k,paths in plan["tasks"].items():
        with np.load(DATA/f"{k}.npz") as d:
            assert [Path(p).stem for p in paths]==list(d["dates"])
            assert (np.diff(d["dates"].astype("datetime64[D]")).astype(int)==1).all()
    data = load_windows((2020,),len(keys),data_dir=DATA,wind_dir=DATA,hour_dir=DATA,original_hhmm=True)
    x,y,ids = data
    assert np.isfinite(x).all() and x.shape[1]==10 and not x[:,9][x[:,0]==0].any()
    loader,_,mask = prepare(data)
    np.testing.assert_array_equal(mask,(y!=-1)&(x[:,1]<1/6)&~(x[:,2:6]>0).any(axis=1))
    far = x[:,1]<1/16
    names,idx = np.unique(ids,return_inverse=True)
    idx = idx.ravel()
    n = len(names)
    positives = np.bincount(idx,weights=(mask&(y==1)).sum((1,2))).astype(int)
    out = dict(manifest=digest(PLAN),selected=len(keys),events=n,windows=len(y),
               unused=sorted(keys-set(names)),eligible=int(mask.sum()),positives=int(positives.sum()),
               positive_events=int((positives>0).sum()),largest=str(names[positives.argmax()]),
               largest_count=int(positives.max()),far_positives=int((mask&far&(y==1)).sum()),
               cases={str(k):dict(windows=int((idx==i).sum()),positives=int(positives[i])) for i,k in enumerate(names)})
    print({k:v for k,v in out.items() if k!="cases"},flush=True)
    out.update(groups={},summary={})
    draws = np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    models = plan["models"]
    boots = {k:[] for k in models}
    order = np.random.default_rng(42).permutation(mask.sum())
    distant = order[far[mask][order]]
    for label,seeds in zip("AB",plan["seeds"]):
        maps = {}
        for k in models:
            model = (BlurGraph() if k.startswith("14.") else BandGraph()).to(DEVICE)
            s = np.zeros(y.shape,dtype=np.float64)
            for seed in seeds:
                model.load_state_dict(torch.load(weights(k,seed),map_location="cpu",weights_only=True))
                s += predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
            maps[k] = s/len(seeds)
        r = stats(maps,y,mask,far)
        for k,s in maps.items():
            b = paired_ap(s,y,mask,idx,draws)
            np.testing.assert_allclose(b[0],r[k]["ap"])
            boots[k].append(b)
            trimmed = mask & (idx!=positives.argmax())[:,None,None]
            r[k]["drop_largest"] = ap(s[trimmed],y[trimmed]==1)
            chosen = distant[np.argsort(-s[mask][distant],kind="stable")[:r["archive"]["far_alerts"]]]
            r[k]["fixed_far_hits"] = int((y[mask][chosen]==1).sum())
            event_ap = []
            for i in np.flatnonzero(positives):
                h = idx==i
                a = ap(s[h][mask[h]],y[h][mask[h]]==1)
                event_ap.append(a)
                out["cases"][str(names[i])][label+"_"+k] = a
            r[k]["event_ap"] = float(np.mean(event_ap))
            print(label,k,r[k],flush=True)
        out["groups"][label] = r
    for k in models:
        s = {m:float(np.mean([d[k][m] for d in out["groups"].values()])) for m in out["groups"]["A"][k]}
        diff = np.mean(boots[k],axis=0)-np.mean(boots["archive"],axis=0)
        s["vs_archive"] = float(diff[0])
        s["ci"] = np.nanpercentile(diff[1:],[2.5,97.5]).tolist()
        out["summary"][k] = s
    (OUT/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(out["summary"],flush=True)


if __name__=="__main__":
    plan = json.loads(PLAN.read_text())
    lock = OUT/"checkpoints.json"
    files = {str(weights(k,s)):digest(weights(k,s)) for k in plan["models"] for group in plan["seeds"] for s in group}
    if lock.exists():
        assert files==json.loads(lock.read_text())
    else:
        lock.write_text(json.dumps(files,indent=2))
    print("Frozen checkpoints",len(files),flush=True)
    end = time.monotonic()+5400
    while "--wait" in sys.argv and not all((DATA/f"{k}.npz").exists() for k in plan["tasks"]):
        if time.monotonic()>end:
            raise TimeoutError("Waiting for all registered files")
        time.sleep(10)
    evaluate(plan)
