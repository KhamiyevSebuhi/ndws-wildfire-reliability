"""M1 matched evaluation, paired resampling of events across both seed groups."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from .wsts_m1 import ARMS
from .wsts_mtl_eval import (ROOT, DATA, load_windows, CASES, h, dest, BlurGraph,
                            infer, stats, fixed_far, paired_ap)
from .wsts_v1_regularization import choose

OUT=ROOT/"m1_results"
OUT.mkdir(exist_ok=True)
MODELS=("archive","14.1","shared",*ARMS)
def read(path):
    return json.loads(path.read_text())
def save(name, obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False))

def curves(keys):
    result={}
    for key in keys:
        result[key]={}
        for arm in MODELS:
            directory=dest(arm,key)
            curve=read(directory/"curve.json")
            selected=choose(curve,.05)["step"]
            assert len(curve)==4
            if arm!="archive":
                marker=read(directory/"complete.json")
                assert marker["selected"]==selected and marker["curve"]==curve
                if arm in ARMS:
                    assert marker["aux_weight"]=={"m1_010":.01,"m1_025":.025}[arm]
            assert (directory/"best.pt").read_bytes()==(directory/f"step_{selected}.pt").read_bytes()
            a,b=curve[-2:]
            delta={s+"_"+m:b[s][m]-a[s][m] for s in ("train","val") for m in ("ap","loss")}
            result[key][arm]=dict(selected=selected,curve=curve,delta=delta,
                warning=h.divergence(dict(curve=curve)))
    return result

@torch.inference_mode()
def score(arm,key,x):
    if arm not in ARMS:
        return infer(arm,key,x)[0]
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
    cache=Path("runs/wsts_ensemble_dev")/name
    if not cv:
        with np.load(cache/"labels.npz") as a:
            for k,v in zip(("ids","mask","far","y"),(ids,mask,far,y)):
                np.testing.assert_array_equal(a[k],v)
    prior=read((ROOT if group==0 else ROOT/"shared_replication")/f"{name}.json")
    jobs=[(f"fold_{i}",ix) for i,ix in enumerate(h.event_folds(ids))] if cv else [
        (f"seed_{s}",slice(None)) for s in range(42+3*group,45+3*group)]
    maps={k:np.zeros(y.shape,np.float64) for k in MODELS}
    report={}
    for key,ix in jobs:
        singles={}
        for arm in MODELS:
            if not cv and arm in ("archive","14.1"):
                continue
            singles[arm]=score(arm,key,x[ix])
            maps[arm][ix]+=singles[arm]
        r=stats(singles,y[ix],mask[ix],far[ix])
        for arm in MODELS[:3]:
            if arm not in r:
                r[arm]=prior[key][arm]
            for m in ("ap","far_ap"):
                np.testing.assert_allclose(r[arm][m],prior[key][arm][m],atol=1e-8)
        report[key]=r
        print(name,key,[(k,round(r[k]["ap"],6),round(r[k]["far_ap"],6)) for k in MODELS],flush=True)
    if not cv:
        for k in MODELS:
            if k in ("archive","14.1"):
                maps[k]=np.load(cache/f"{group}_{k}.npy",mmap_mode="r")
            else:
                maps[k]/=3
    pooled=stats(maps,y,mask,far)
    fixed_far(maps,y,mask,far,pooled)
    for arm in MODELS[:3]:
        for k in ("ap","far_ap","hits","fixed_far_hits"):
            np.testing.assert_allclose(pooled[arm][k],prior["pooled"][arm][k],atol=1e-8)
    report["pooled"]=pooled
    report["mean"]={k:{m:float(np.mean([report[j][k][m] for j,_ in jobs])) for m in ("ap","far_ap")} for k in MODELS}
    print(name,group,report["mean"],flush=True)
    names,idx=np.unique(ids,return_inverse=True)
    n=len(names)
    draws=np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    boot={"events":names}
    for metric,region in (("far_ap",mask&far),("ap",mask)):
        for arm in MODELS:
            a=paired_ap(maps[arm],y,region,idx.ravel(),draws)
            np.testing.assert_allclose(a[0],pooled[arm][metric])
            boot[metric+arm]=a
    np.savez(OUT/f"{name}_{group}.npz",**boot)
    save(f"{name}_{group}.json",report)

if __name__=="__main__":
    job=sys.argv[1]
    if job=="cv":
        save("cv_curves.json",curves([f"fold_{i}" for i in range(3)]))
        evaluate("cv",0)
    else:
        group=int(job)
        save(f"curves_{group}.json",curves([f"seed_{i}" for i in range(42+3*group,45+3*group)]))
        for name in ("2023_remaining","2020"):
            evaluate(name,group)
