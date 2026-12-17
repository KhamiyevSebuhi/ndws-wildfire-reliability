"""H6 paired comparisons, using identical held events and frozen decisions."""
import sys
import json
import numpy as np
import torch
from .wsts_h6 import OUT, STANDARD, ARMS
from .wsts_h5 import OOF, training, event_folds, BandGraph, read
from .wsts_h2_eval import (DEVICE,prepare,load,DATA,WIND,NEW_2023,DATA_2023,DATA_2022,
    DATA_2016,SEEDS,NEW,predict,resample,folder,CACHE,REPL,report,average_precision,infer)


def fixed_distant_budget(maps,data,mask,budget):
    far = mask & (data[0][:,1] < 1/16)
    truth = data[1][far]==1
    names,ids = np.unique(data[2],return_inverse=True)
    event = np.repeat(ids.ravel(),far.sum((1,2)))
    order = np.random.default_rng(42).permutation(len(truth))
    rows = {}
    for k,v in maps.items():
        z = v[far][order]
        threshold = np.partition(z,len(z)-budget)[-budget]
        above = np.flatnonzero(z>threshold)
        tied = np.flatnonzero(z==threshold)[:budget-len(above)]
        chosen = order[np.concatenate((above,tied))]
        assert len(chosen)==budget
        hits = chosen[truth[chosen]]
        counts = np.bincount(event[hits],minlength=len(names))
        rows[k] = dict(budget=budget,hits=len(hits),positive_events=int((counts>0).sum()),
                       by_event=dict(zip(names.tolist(),counts.tolist())))
    return rows


def outputs(key,loader):
    model = BandGraph().to(DEVICE)
    result = {}
    for arm in ("standard",*ARMS):
        root = STANDARD/key if arm=="standard" else OUT/key/arm
        row = json.loads((root/"complete.json").read_text())
        for end in (False,True):
            k = arm+"_end" if end else arm
            if end and row["selected"]==row["stopped"]:
                result[k] = result[arm]
                continue
            path = f"step_{row['stopped']}" if end else "best"
            model.load_state_dict(read(root/f"{path}.pt"))
            result[k] = predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
    return result


def cv():
    data = training()
    x,y,ids = data
    with np.load(OOF/"oof.npz") as f:
        np.testing.assert_array_equal(ids,f["ids"])
        np.testing.assert_array_equal(y,f["y"])
        base,fold,mask = f["scores"],f["fold"],f["mask"]
    maps = dict(archive=base)
    results = {}
    for i,held in enumerate(event_folds(ids)):
        assert np.array_equal(fold==i,held)
        subset = tuple(a[held] for a in data)
        loader,_,m = prepare(subset)
        np.testing.assert_array_equal(m,mask[held])
        for k,v in outputs(f"fold_{i}",loader).items():
            if k not in maps:
                maps[k] = np.full_like(base,np.nan)
            maps[k][held] = v
        results[str(i)] = report({k:v[held] for k,v in maps.items()},subset,m)
    assert all(np.isfinite(s).all() for s in maps.values())
    results["pooled"] = report(maps,data,mask)
    results["fixed_far"] = fixed_distant_budget(maps,data,mask,results["pooled"]["archive"]["far_alerts"])
    ref = json.loads((STANDARD/"cv.json").read_text())
    for name in ("0","1","2","pooled"):
        for k,v in (("standard","best"),("archive","archive")):
            np.testing.assert_allclose(results[name][k]["ap"],ref[name][v]["ap"],atol=1e-8)
    results["mean"] = {k:float(np.mean([results[str(i)][k]["ap"] for i in range(3)])) for k in maps}
    groups,g = np.unique(ids,return_inverse=True)
    ev = np.repeat(g.ravel(),mask.sum((1,2)))
    t = y[mask]==1
    largest = np.bincount(ev[t]).argmax()
    keep = ev!=largest
    results["drop"] = dict(excluded_id=str(groups[largest]),**{k:average_precision(v[mask][keep],t[keep]) for k,v in maps.items()})
    print(results["mean"],results["drop"],flush=True)
    (OUT/"cv.json").write_text(json.dumps(results,indent=2,allow_nan=False))


def assess(name,path,wind,year,group):
    n = 12 if name=="validation" else len(list(path.glob(f"{year}_fire_*.npz")))
    data = load(path,(year,),n,wind)
    loader,y,mask = prepare(data)
    seeds = (SEEDS,NEW)[group]
    maps = {}
    individual = []
    for seed in seeds:
        pred = outputs(f"seed_{seed}",loader)
        pred["archive"] = infer(folder("bands",seed),loader)
        individual.append({k:average_precision(v[mask],y[mask]==1) for k,v in pred.items()})
        for k,v in pred.items():
            if k not in maps:
                maps[k] = np.zeros(y.shape)
            maps[k] += v
    for v in maps.values():
        v /= len(seeds)
    r = report(maps,data,mask)
    ref = json.loads(((REPL if group else CACHE)/"evaluation.json").read_text())[name]["bands" if group else "566"]
    np.testing.assert_allclose(r["archive"]["ap"],ref["ap"],atol=1e-8)
    prior = json.loads((STANDARD/f"evaluation_{group}.json").read_text())[name]["best"]
    np.testing.assert_allclose(r["standard"]["ap"],prior["ap"],atol=1e-8)
    if name=="2023_remaining":
        assert len(y)==191 and r["archive"]["positives"]==877
        groups,ids = np.unique(data[2],return_inverse=True)
        ng = len(groups)
        draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
        def bootstrap(k):
            b = resample(maps[k],y,mask,ids,draws)
            np.testing.assert_allclose(b[0],r[k]["ap"])
            return b[1:]
        boots = {k:bootstrap(k) for k in ("archive","standard",*ARMS)}
        for arm in ARMS:
            for k in ("archive","standard"):
                r[arm]["ci_"+k] = np.nanpercentile(boots[arm]-boots[k],[2.5,97.5]).tolist()
    print(name,group,[(k,round(v["ap"],7),v["far_hits"]) for k,v in r.items()],flush=True)
    r["fixed_far"] = fixed_distant_budget(maps,data,mask,r["archive"]["far_alerts"])
    r["individual"] = individual
    return r


if __name__=="__main__":
    cases = {"2023_remaining":(NEW_2023,NEW_2023,2023),"validation":(DATA,WIND,2018),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    for job in sys.argv[1:] or ["cv","0","1"]:
        if job=="cv":
            cv()
            continue
        results = {}
        for name,spec in cases.items():
            results[name] = assess(name,*spec,int(job))
            (OUT/f"evaluation_{job}.json").write_text(json.dumps(results,indent=2,allow_nan=False))
