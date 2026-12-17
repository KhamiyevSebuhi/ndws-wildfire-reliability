"""Event-held-out and previously examined year comparisons. No model selection."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from .wsts_mtl_repeat import (ROOT, ARMS, SEEDS, Dual, BlurGraph, h, train_data,
                              repeat_target, CASES, checkpoint)
from .wsts_independent_eval import paired_ap, DATA, load_windows
from .wsts_h7_eval import stats, ap, folder, BandGraph
from .wsts_h14_eval import fixed_far
MODELS=("archive","14.1",*ARMS)

def dest(arm,key):
    if arm=="archive":
        return h.OOF/key if key.startswith("fold") else folder("bands",int(key[5:]))
    return checkpoint(key,arm) if arm=="14.1" else ROOT/arm/key

@torch.inference_mode()
def infer(arm,key,x):
    model={"archive":BandGraph,"14.1":BlurGraph,"shared":BlurGraph,"dual":Dual}[arm]()
    model.load_state_dict(torch.load(dest(arm,key)/"best.pt",map_location="cpu",weights_only=True))
    model.cuda().eval()
    scores,aux=[],[]
    for b in torch.from_numpy(x).split(8):
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
            main=model(b.cuda())[:,0]
        repeat=model.repeat_logits if arm=="dual" else main
        scores.append(main.float().sigmoid().cpu().numpy())
        aux.append(repeat.float().sigmoid().cpu().numpy())
    return np.concatenate(scores),np.concatenate(aux)

def evaluate(name):
    cv=name=="cv"
    if cv:
        d,z=train_data()
    elif name=="2020":
        d=load_windows((2020,),106,data_dir=DATA,wind_dir=DATA,hour_dir=DATA,original_hhmm=True)
        z=repeat_target(d,[DATA])
    else:
        path,wind,year=CASES[name]
        d=h.load(path,(year,),44,wind)
        z=repeat_target(d,[path])
    x,y,ids=d
    mask=h.prepare(d)[2]
    far=x[:,1]<1/16
    cache=Path("runs/wsts_ensemble_dev")/name
    if not cv:
        with np.load(cache/"labels.npz") as a:
            for k,v in zip(("ids","mask","far","y"),(ids,mask,far,y)):
                np.testing.assert_array_equal(a[k],v)
    report={}
    maps={k:np.zeros(y.shape,np.float64) for k in MODELS}
    jobs=[(f"fold_{i}",ix) for i,ix in enumerate(h.event_folds(ids))] if cv else [
        (f"seed_{s}",slice(None)) for s in SEEDS]
    for arm in MODELS:
        summed=np.zeros(y.shape,np.float64)
        for key,ix in jobs:
            s,a=infer(arm,key,x[ix])
            maps[arm][ix]+=s
            summed[ix]+=a
            m=stats({arm:s},y[ix],mask[ix],far[ix])[arm]
            active=z[ix]!=-1
            m["repeat_ap"]=ap(a[active],z[ix][active]==1)
            if arm!="archive":
                r=json.loads((dest(arm,key)/"complete.json").read_text())
                m.update(selected=r["selected"],warning=r["warning"],curve=r["curve"])
            report.setdefault(key,{})[arm]=m
            print(key,arm,round(m["ap"],6),round(m["repeat_ap"],4),flush=True)
        if not cv:
            maps[arm]/=len(jobs)
            summed/=len(jobs)
            if arm in ("archive","14.1"):
                np.testing.assert_allclose(maps[arm][mask],np.load(cache/f"0_{arm}.npy")[mask],atol=1e-7)
        report.setdefault("repeat",{})[arm]=ap(summed[z!=-1],z[z!=-1]==1)
    combined=stats(maps,y,mask,far)
    fixed_far(maps,y,mask,far,combined)
    report["pooled"]=combined
    report["mean"]={arm:float(np.mean([report[k][arm]["ap"] for k,_ in jobs])) for arm in MODELS}
    print(name,report["mean"],combined,flush=True)
    names,idx=np.unique(ids,return_inverse=True)
    n=len(names)
    draws=np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    boot={arm:paired_ap(s,y,mask,idx.ravel(),draws) for arm,s in maps.items()}
    for arm,b in boot.items():
        np.testing.assert_allclose(b[0],combined[arm]["ap"])
    for arm in ARMS:
        for ref in MODELS[:MODELS.index(arm)]:
            report[arm+"_vs_"+ref]=np.nanpercentile(boot[arm]-boot[ref],[2.5,97.5]).tolist()
    (ROOT/f"{name}.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    for name in sys.argv[1:] or ("cv","2023_remaining","2020"):
        evaluate(name)
