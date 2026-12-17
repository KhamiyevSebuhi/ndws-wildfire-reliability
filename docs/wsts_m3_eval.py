"""M3 evaluation. Reuse M1's frozen reference results and paired event draws."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from .wsts_m3 import M3, ARMS
from .wsts_m1_eval import OUT as PREV, read, choose
from .wsts_mtl_eval import (ROOT, DATA, load_windows, CASES, h, dest, BlurGraph,
                            stats, paired_ap)
from src.evaluate_spread import top_one_percent

OUT=ROOT/"m3_results"
OUT.mkdir(exist_ok=True)
REFS=("archive","14.1","shared","m1_025")

def save(name, obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False))

def curves(keys,file):
    previous=read(PREV/file)
    result={}
    for key in keys:
        result[key]={arm:previous[key][arm] for arm in REFS}
        for arm in (*REFS,*ARMS):
            directory=dest(arm,key)
            curve=read(directory/"curve.json")
            selected=choose(curve,.05)["step"]
            assert len(curve)==4
            assert (directory/"best.pt").read_bytes()==(directory/f"step_{selected}.pt").read_bytes()
            if arm in REFS:
                assert result[key][arm]["curve"]==curve and result[key][arm]["selected"]==selected
                continue
            marker=read(directory/"complete.json")
            assert marker["selected"]==selected and marker["curve"]==curve
            assert marker["dropout"]==.15 and (marker["aux_weight"],marker["decay"])==M3[arm]
            a,b=curve[-2:]
            delta={s+"_"+m:b[s][m]-a[s][m] for s in ("train","val") for m in ("ap","loss")}
            result[key][arm]=dict(selected=selected,curve=curve,delta=delta,
                warning=h.divergence(dict(curve=curve)))
    save(file,result)

@torch.inference_mode()
def score(arm,key,x):
    model=BlurGraph()
    model.load_state_dict(torch.load(dest(arm,key)/"best.pt",map_location="cpu",weights_only=True))
    model.cuda().eval()
    out=[]
    for batch in torch.from_numpy(x).split(8):
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
            z=model(batch.cuda())[:,0]
        out.append(z.float().sigmoid().cpu().numpy())
    return np.concatenate(out)

def evaluate(name,group):
    cv=name=="cv"
    if cv:
        d=h.training()
    elif name=="2020":
        d=load_windows((2020,),106,data_dir=DATA,wind_dir=DATA,hour_dir=DATA,original_hhmm=True)
    else:
        path,wind,year=CASES[name]
        d=h.load(path,(year,),44,wind)
    x,y,ids=d
    mask=h.prepare(d)[2]
    far=x[:,1]<1/16
    label_file=h.OOF/"oof.npz" if cv else Path("runs/wsts_ensemble_dev")/name/"labels.npz"
    with np.load(label_file) as a:
        for k,v in zip(("ids","mask","y"),(ids,mask,y)):
            np.testing.assert_array_equal(a[k],v)
        if not cv:
            np.testing.assert_array_equal(a["far"],far)
    previous=read(PREV/f"{name}_{group}.json")
    jobs=[(f"fold_{i}",ix) for i,ix in enumerate(h.event_folds(ids))] if cv else [
        (f"seed_{s}",slice(None)) for s in range(42+3*group,45+3*group)]
    maps={k:np.zeros(y.shape,np.float64) for k in ARMS}
    report={}
    for key,ix in jobs:
        singles={arm:score(arm,key,x[ix]) for arm in ARMS}
        for arm in ARMS:
            maps[arm][ix]+=singles[arm]
        r=stats(singles,y[ix],mask[ix],far[ix])
        r.update({arm:previous[key][arm] for arm in REFS})
        report[key]=r
        print(name,key,[(k,round(r[k]["ap"],6),round(r[k]["far_ap"],6)) for k in ARMS],flush=True)
    if not cv:
        for k in maps:
            maps[k]/=3
    pooled=stats(maps,y,mask,far)
    pooled.update({arm:previous["pooled"][arm] for arm in REFS})
    order=np.random.default_rng(42).permutation(mask.sum())
    distant=order[far[mask][order]]
    budget=pooled["archive"]["far_alerts"]
    truth=y[mask]==1
    for k,v in maps.items():
        chosen=distant[np.argsort(-v[mask][distant],kind="stable")[:budget]]
        pooled[k]["fixed_far_hits"]=int(truth[chosen].sum())
    report["pooled"]=pooled
    report["mean"]={k:{m:float(np.mean([report[j][k][m] for j,_ in jobs])) for m in ("ap","far_ap")} for k in pooled}
    print(name,group,report["mean"],flush=True)
    names,idx=np.unique(ids,return_inverse=True)
    n=len(names)
    draws=np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    boot={"events":names}
    with np.load(PREV/f"{name}_{group}.npz") as old:
        np.testing.assert_array_equal(old["events"],names)
        for metric,region in (("far_ap",mask&far),("ap",mask)):
            for arm in pooled:
                a=old[metric+arm] if arm in REFS else paired_ap(maps[arm],y,region,idx.ravel(),draws)
                np.testing.assert_allclose(a[0],pooled[arm][metric])
                boot[metric+arm]=a
    np.savez(OUT/f"{name}_{group}.npz",**boot)
    save(f"{name}_{group}.json",report)

if __name__=="__main__":
    job=sys.argv[1]
    if job=="cv":
        curves([f"fold_{i}" for i in range(3)],"cv_curves.json")
        evaluate("cv",0)
    else:
        group=int(job)
        curves([f"seed_{i}" for i in range(42+3*group,45+3*group)],f"curves_{group}.json")
        for name in ("2023_remaining","2020"):
            evaluate(name,group)
