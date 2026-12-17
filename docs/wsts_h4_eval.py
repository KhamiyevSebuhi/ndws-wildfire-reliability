"""Evaluate matched H4 checkpoints without tuning on external groups."""
import json
import sys
import numpy as np
import torch
from .wsts_h4 import OUT, ARMS, OOF, ResidualGate, training, event_folds
from .wsts_h1_history import infer, summary, average_precision
from .wsts_ssl_replicate_eval import (DEVICE,prepare,load,DATA,WIND,NEW_2023,DATA_2023,DATA_2022,
    DATA_2016,SEEDS,NEW,predict,resample,folder,CACHE,OUT as REPL)


def candidate(key,arm,loader,end=False,audit=None):
    dest = OUT/key/arm
    record = json.loads((dest/"complete.json").read_text())
    name = "step_{}.pt".format(record["stopped"]) if end else "best.pt"
    model = ResidualGate(constant=arm=="constant")
    model.load_state_dict(torch.load(dest/name,map_location="cpu",weights_only=True))
    if audit is not None:
        model.gain_audit = []
    scores = predict(model.to(DEVICE),loader,DEVICE,torch.cuda.is_bf16_supported())
    if audit is not None:
        g = torch.cat(model.gain_audit).float()
        audit[key+"_"+arm] = dict(quantiles=torch.quantile(g,torch.tensor([.05,.5,.95])).tolist(),
                                  low=float((g<.1).float().mean()),high=float((g>1.9).float().mean()),
                                  spatial_std=float(g.flatten(1).std(1).mean()))
    return scores


def report(maps,data,mask):
    p = data[0][:,1][mask]
    truth = data[1][mask]==1
    return summary({k:v[mask] for k,v in maps.items()},p,truth)


def cv():
    data = training()
    x,y,ids = data
    with np.load(OOF/"oof.npz") as f:
        np.testing.assert_array_equal(ids,f["ids"])
        np.testing.assert_array_equal(y,f["y"])
        base,fold,mask = f["scores"],f["fold"],f["mask"]
    maps = dict(base=base)
    for k in (*ARMS,"adaptive_end","half","zero"):
        maps[k] = np.full_like(base,np.nan)
    results = {}
    for i,held in enumerate(event_folds(ids)):
        assert np.array_equal(fold==i,held)
        subset = tuple(a[held] for a in data)
        loader,_,m = prepare(subset)
        np.testing.assert_array_equal(m,mask[held])
        for arm in ARMS:
            maps[arm][held] = candidate(f"fold_{i}",arm,loader)
        maps["adaptive_end"][held] = candidate(f"fold_{i}","adaptive",loader,True)
        fixed = ResidualGate(constant=True)
        state = torch.load(OOF/f"fold_{i}"/"best.pt",map_location="cpu",weights_only=True)
        fixed.load_state_dict(state,strict=False)
        fixed.to(DEVICE)
        for label,bias in (("unit",0.),("half",-np.log(3)),("zero",-100.)):
            with torch.no_grad():
                fixed.gain.bias.fill_(float(bias))
            z = predict(fixed,loader,DEVICE,torch.cuda.is_bf16_supported())
            if label=="unit":
                np.testing.assert_array_equal(z,base[held])
            else:
                maps[label][held] = z
        results[str(i)] = report({k:v[held] for k,v in maps.items()},subset,m)
    assert all(np.isfinite(s).all() for s in maps.values())
    results["pooled"] = report(maps,data,mask)
    results["mean"] = {k:float(np.mean([results[str(i)][k]["ap"] for i in range(3)])) for k in maps}
    groups,g = np.unique(ids,return_inverse=True)
    ev = np.repeat(g.ravel(),mask.sum((1,2)))
    t = y[mask]==1
    largest = np.bincount(ev[t]).argmax()
    keep = ev!=largest
    results["drop"] = dict(event=str(groups[largest]),**{k:average_precision(v[mask][keep],t[keep]) for k,v in maps.items()})
    print(results["mean"],results["drop"],flush=True)
    (OUT/"cv.json").write_text(json.dumps(results,indent=2,allow_nan=False))


def assess(name,path,wind,year,group):
    n = 12 if name=="validation" else len(list(path.glob(f"{year}_fire_*.npz")))
    data = load(path,(year,),n,wind)
    loader,y,mask = prepare(data)
    results = []
    for i,seeds in enumerate((SEEDS,NEW)):
        if i != group:
            continue
        maps = {k:np.zeros(y.shape) for k in ("base",*ARMS,"adaptive_end")}
        audit = {}
        for seed in seeds:
            key = f"seed_{seed}"
            maps["base"] += infer(folder("bands",seed),loader)
            for arm in ARMS:
                scores = candidate(key,arm,loader,audit=audit)
                maps[arm] += scores
                if arm=="adaptive":
                    selected = scores
            row = json.loads((OUT/key/"adaptive"/"complete.json").read_text())
            maps["adaptive_end"] += candidate(key,"adaptive",loader,True) if row["selected"]!=row["stopped"] else selected
        for v in maps.values():
            v /= len(seeds)
        r = report(maps,data,mask)
        ref = json.loads(((REPL if i else CACHE)/"evaluation.json").read_text())[name]["bands" if i else "566"]
        np.testing.assert_allclose(r["base"]["ap"],ref["ap"],atol=1e-8)
        if name=="2023_remaining":
            assert len(y)==191 and r["base"]["positives"]==877
            groups,ids = np.unique(data[2],return_inverse=True)
            ng = len(groups)
            draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
            def bootstrap(k):
                b = resample(maps[k],y,mask,ids,draws)
                np.testing.assert_allclose(b[0],r[k]["ap"])
                return b[1:]
            a = bootstrap("adaptive")
            for comparison in ("base","constant"):
                d = a-bootstrap(comparison)
                r["adaptive"]["ci_"+comparison] = np.nanpercentile(d,[2.5,97.5]).tolist()
        print(name,i,[(k,round(v["ap"],7),v["far_hits"]) for k,v in r.items()],flush=True)
        r["gain_audit"] = audit
        results.append(r)
    return results[0]


if __name__=="__main__":
    if not sys.argv[1:] or "cv" in sys.argv[1:]:
        cv()
    cases = {"2023_remaining":(NEW_2023,NEW_2023,2023),"validation":(DATA,WIND,2018),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    groups = [int(g) for g in sys.argv[1:] if g!="cv"] if len(sys.argv)>1 else [0,1]
    for group in groups:
        results = {}
        for name,spec in cases.items():
            results[name] = assess(name,*spec,group)
            (OUT/f"evaluation_{group}.json").write_text(json.dumps(results,indent=2,allow_nan=False))