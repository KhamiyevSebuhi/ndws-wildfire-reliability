"""Paired seed and event diagnostics, keeping the original global alert budget."""
import json
import numpy as np
import torch
from .wsts_ssl_replicate import CACHE, OUT, NEW, folder
from .wsts_exposure_eval import (BandGraph, DEVICE, load, DATA, WIND, NEW_2023, DATA_2023,
    DATA_2022, DATA_2016, predict, prepare, metrics, resample, SEEDS)
from src.evaluate_spread import top_one_percent


def breakdown(scores, proximity, truth, order, event, names):
    ix = top_one_percent(scores, order)
    over = proximity < 1/16
    chosen = ix[over[ix]]
    hits = chosen[truth[chosen]]
    def counts(indices):
        return np.bincount(event[indices], minlength=len(names)).tolist()
    return {str(name):dict(positives=n, alerts=a, hits=h)
            for name,n,a,h in zip(names,counts(over & truth),counts(chosen),counts(hits))}


def assess(name, path, wind, year, training):
    special = name=="2023_remaining"
    n = 12 if name=="validation" else len(list(path.glob(f"{year}_fire_*.npz")))
    data = load(path,(year,),n,wind)
    loader,y,mask = prepare(data)
    truth = y[mask]==1
    p = data[0][:,1][mask]
    order = np.random.default_rng(42).permutation(len(truth))
    groups,ids = np.unique(data[2],return_inverse=True)
    ids = ids.ravel()
    event = np.repeat(ids,mask.sum((1,2)))
    ng = len(groups)
    model = BandGraph().to(DEVICE)
    results,boots = {},{}
    if special:
        assert len(y)==191 and truth.sum()==877 and (truth & (p<1/16)).sum()==389
        draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
        old = json.loads((CACHE/"evaluation.json").read_text())[name]
    for key in ("bands","ssl"):
        for tag,seeds in [("",NEW)]+([("_old",SEEDS),("_end",NEW)] if special else []):
            total = np.zeros_like(y,dtype=float)
            single = {}
            for seed in seeds:
                root = folder("bands",seed) if key=="bands" else CACHE/"ssl"/f"seed_{seed}"
                checkpoint = root/("step_680.pt" if tag=="_end" else "best.pt")
                model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
                s = predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
                assert s.shape==y.shape and np.isfinite(s).all()
                total += s
                if special:
                    single[seed] = metrics(s[mask],p,truth,order)
            total /= len(seeds)
            r = metrics(total[mask],p,truth,order)
            if name=="validation":
                np.testing.assert_allclose(r["ap"],training[key]["validation"]["ap"],atol=1e-8)
            if special:
                r["individual"] = single
                r["events"] = breakdown(total[mask],p,truth,order,event,groups)
                for field in ("hits","alerts","positives"):
                    target = "far_total" if field=="positives" else "far_"+field
                    assert sum(v[field] for v in r["events"].values())==r[target]
                if tag=="_old":
                    ref = old["566" if key=="bands" else "ssl"]
                    for field in ("ap","hits","far_hits","far_alerts"):
                        np.testing.assert_allclose(r[field],ref[field],atol=1e-8)
                elif not tag:
                    b = resample(total,y,mask,ids,draws)
                    np.testing.assert_allclose(b[0],r["ap"])
                    boots[key] = b[1:]
            results[key+tag] = r
    if special:
        diff = boots["ssl"]-boots["bands"]
        results["ssl"]["ci_vs_bands"] = np.nanpercentile(diff,[2.5,97.5]).tolist()
        results["ssl"]["undefined"] = int(np.isnan(diff).sum())
    print(name,{k:(round(v["ap"],6),v["far_hits"]) for k,v in results.items()},flush=True)
    return results


if __name__=="__main__":
    training = json.loads((OUT/"training.json").read_text())
    results = {}
    for name,spec in {"2023_remaining":(NEW_2023,NEW_2023,2023),"validation":(DATA,WIND,2018),
                      "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
                      "2016":(DATA_2016,DATA_2016,2016)}.items():
        results[name] = assess(name,*spec,training)
        (OUT/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))
