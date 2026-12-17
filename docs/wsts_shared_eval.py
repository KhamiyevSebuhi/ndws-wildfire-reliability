"""Seed sensitivity of Shared. Keep the original mask and seed group A report intact."""
from pathlib import Path
import json
import numpy as np
from .wsts_shared_repeat import SEEDS
from .wsts_mtl_eval import (ROOT, DATA, load_windows, CASES, h, infer, dest,
                            stats, fixed_far, paired_ap)

MODELS = ("archive","14.1","shared")
OUT = ROOT/"shared_replication"

def curves():
    all_rows = {}
    for seed in SEEDS:
        key = f"seed_{seed}"
        all_rows[key] = {}
        for arm in MODELS:
            filename = "replication.json" if arm=="archive" else "complete.json"
            r = json.loads((dest(arm,key)/filename).read_text())
            assert [c["step"] for c in r["curve"]]==[170,340,510,680]
            a,b = r["curve"][-2:]
            changes = {s+"_"+m:b[s][m]-a[s][m] for s in ("train","val") for m in ("ap","loss")}
            warning = h.divergence(r)
            assert warning == r.get("warning",warning)
            all_rows[key][arm] = dict(selected=r["selected"],warning=warning,delta=changes,curve=r["curve"])
            print(seed,arm,r["selected"],warning,[round(v,6) for v in changes.values()])
    (OUT/"curves.json").write_text(json.dumps(all_rows,indent=2))

def evaluate(name):
    if name=="2020":
        d=load_windows((2020,),106,data_dir=DATA,wind_dir=DATA,hour_dir=DATA,original_hhmm=True)
    else:
        path,wind,year=CASES[name]
        d=h.load(path,(year,),44,wind)
    x,y,ids=d
    mask=h.prepare(d)[2]
    far=x[:,1]<1/16
    cache=Path("runs/wsts_ensemble_dev")/name
    with np.load(cache/"labels.npz") as a:
        for k,v in zip(("ids","mask","far","y"),(ids,mask,far,y)):
            np.testing.assert_array_equal(a[k],v)
    results={}
    sums={arm:np.zeros(y.shape,np.float64) for arm in MODELS}
    for seed in SEEDS:
        key=f"seed_{seed}"
        maps={}
        for arm in MODELS:
            s,_=infer(arm,key,x)
            maps[arm]=s
            sums[arm]+=s
        results[key]=stats(maps,y,mask,far)
        fixed_far(maps,y,mask,far,results[key])
        print(name,seed,[(k,round(v["far_ap"],7)) for k,v in results[key].items()],flush=True)
    for arm,s in sums.items():
        s/=len(SEEDS)
        if arm!="shared":
            np.testing.assert_allclose(s[mask],np.load(cache/f"1_{arm}.npy")[mask],atol=1e-7)
    pooled=stats(sums,y,mask,far)
    fixed_far(sums,y,mask,far,pooled)
    results["pooled"]=pooled
    print(name,pooled,flush=True)
    names,idx=np.unique(ids,return_inverse=True)
    n=len(names)
    draws=np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    for metric,m in (("far_ap",mask&far),("ap",mask)):
        boot={arm:paired_ap(s,y,m,idx.ravel(),draws) for arm,s in sums.items()}
        for arm,b in boot.items():
            np.testing.assert_allclose(b[0],pooled[arm][metric])
        for ref in MODELS[:2]:
            diff=boot["shared"]-boot[ref]
            results[f"{metric}_vs_{ref}"]=dict(delta=diff[0],interval=np.nanpercentile(diff[1:],[2.5,97.5]).tolist(),
                finite=int(np.isfinite(diff[1:]).sum()))
    (OUT/f"{name}.json").write_text(json.dumps(results,indent=2,allow_nan=False))

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    curves()
    for cohort in ("2023_remaining","2020"):
        evaluate(cohort)
