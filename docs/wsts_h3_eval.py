"""Reproduce H2 scores, compare matched age and shuffled fits."""
import json
import sys
import numpy as np
import torch
from .wsts_h3 import OUT, OOF, AgeGraph, training, event_folds
from .wsts_h2_eval import (OUT as H2, candidate as prior, infer, report, average_precision,
    DEVICE,prepare,load,DATA,WIND,NEW_2023,DATA_2023,DATA_2022,DATA_2016,
    SEEDS,NEW,predict,resample,folder)


def predictions(key,loader,swap=False):
    scores = {"history":prior(key,"history",loader)}
    for arm in ("age","shuffle"):
        dest = OUT/key/arm
        row = json.loads((dest/"complete.json").read_text())
        model = AgeGraph(shuffle=arm=="shuffle").to(DEVICE)
        def run(checkpoint):
            model.load_state_dict(torch.load(dest/checkpoint,map_location="cpu",weights_only=True))
            return predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
        scores[arm] = run("best.pt")
        if arm=="age" and swap:
            model.shuffle = True
            scores["swap"] = predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
            model.shuffle = False
        scores[arm+"_end"] = scores[arm] if row["selected"]==row["stopped"] else run(f"step_{row['stopped']}.pt")
    return scores


def verify(r,ref):
    for key in ("base","history"):
        np.testing.assert_allclose(r[key]["ap"],ref[key]["ap"],atol=1e-8)
        assert r[key]["far_hits"]==ref[key]["far_hits"]


def cv():
    data = training()
    x,y,ids = data
    with np.load(OOF/"oof.npz") as f:
        np.testing.assert_array_equal(ids,f["ids"])
        np.testing.assert_array_equal(y,f["y"])
        base,fold,mask = f["scores"],f["fold"],f["mask"]
    maps = dict(base=base)
    results = {}
    ref = json.loads((H2/"cv.json").read_text())
    for i,held in enumerate(event_folds(ids)):
        assert np.array_equal(fold==i,held)
        subset = tuple(a[held] for a in data)
        loader,_,m = prepare(subset)
        np.testing.assert_array_equal(m,mask[held])
        for k,v in predictions(f"fold_{i}",loader).items():
            if k not in maps:
                maps[k] = np.full_like(base,np.nan)
            maps[k][held] = v
        results[str(i)] = report({k:v[held] for k,v in maps.items()},subset,m)
        verify(results[str(i)],ref[str(i)])
    assert all(np.isfinite(s).all() for s in maps.values())
    results["pooled"] = report(maps,data,mask)
    verify(results["pooled"],ref["pooled"])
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
    special = name=="2023_remaining"
    n = 12 if name=="validation" else len(list(path.glob(f"{year}_fire_*.npz")))
    data = load(path,(year,),n,wind)
    loader,y,mask = prepare(data)
    seeds = (SEEDS,NEW)[group]
    maps = {}
    for seed in seeds:
        pred = predictions(f"seed_{seed}",loader,special)
        pred["base"] = infer(folder("bands",seed),loader)
        for k,v in pred.items():
            if k not in maps:
                maps[k] = np.zeros(y.shape)
            maps[k] += v
    for v in maps.values():
        v /= len(seeds)
    r = report(maps,data,mask)
    verify(r,json.loads((H2/f"evaluation_{group}.json").read_text())[name])
    if special:
        assert len(y)==191 and r["base"]["positives"]==877
        groups,ids = np.unique(data[2],return_inverse=True)
        ng = len(groups)
        draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
        def bootstrap(k):
            b = resample(maps[k],y,mask,ids,draws)
            np.testing.assert_allclose(b[0],r[k]["ap"])
            return b[1:]
        a = bootstrap("age")
        for other in ("base","history","shuffle"):
            r["age"]["ci_"+other] = np.nanpercentile(a-bootstrap(other),[2.5,97.5]).tolist()
    print(name,group,[(k,round(v["ap"],8),v["far_hits"]) for k,v in r.items()],flush=True)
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
