"""Frozen ensemble replay on the previously examined 2020 holdout."""
import json
import numpy as np
from src.wsts_ensemble import blend
from .wsts_ensemble_cache import ROOT, MODELS, fixed, predict_data, verify_checkpoints


def main():
    selected = json.loads((ROOT/"weights.json").read_text())
    assert list(selected)==["E1","E2","E3","E4"]
    verify_checkpoints()
    plan = json.loads(fixed.PLAN.read_text())
    previous = json.loads((fixed.OUT/"summary.json").read_text())
    assert previous["manifest"]==fixed.digest(fixed.PLAN)
    assert not set(plan["tasks"]) & set(json.loads((ROOT/"development_events.json").read_text()))
    data = fixed.load_windows((2020,),len(plan["tasks"]),data_dir=fixed.DATA,wind_dir=fixed.DATA,
                              hour_dir=fixed.DATA,original_hhmm=True)
    predict_data(data,"2020")
    del data
    folder = ROOT/"2020"
    with np.load(folder/"labels.npz") as d:
        y,mask,far,ids = (d[k] for k in ("y","mask","far","ids"))
    names,idx = np.unique(ids,return_inverse=True)
    idx = idx.ravel()
    n = len(names)
    assert n==105 and len(ids)==626 and mask.sum()==9517702 and (y[mask]==1).sum()==19314
    draws = np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    order = np.random.default_rng(42).permutation(mask.sum())
    distant = order[far[mask][order]]
    positive = y[mask]==1
    trimmed = mask & (ids!=previous["largest"])[:,None,None]
    result = dict(weights_sha256=fixed.digest(ROOT/"weights.json"),groups={"A":{},"B":{}},summary={})
    boot = {}
    for k in (*MODELS,*selected):
        bs = []
        for i,label in enumerate("AB"):
            def get(arm):
                return np.load(folder/f"{i}_{arm}.npy",mmap_mode="r")
            s = get(k) if k in MODELS else blend([get(m) for m in MODELS[1:]],far,selected[k])
            r = fixed.stats({k:s},y,mask,far)[k]
            if k in MODELS:
                ref = previous["groups"][label][k]
                np.testing.assert_allclose(r["ap"],ref["ap"])
                assert r["hits"]==ref["hits"]
            budget = previous["groups"][label]["archive"]["far_alerts"]
            chosen = distant[np.argsort(-s[mask][distant],kind="stable")[:budget]]
            r["fixed_far_hits"] = int(positive[chosen].sum())
            r["drop_largest"] = fixed.ap(s[trimmed],y[trimmed]==1)
            event_ap = []
            for j in range(n):
                h = idx==j
                target = y[h][mask[h]]==1
                if target.any():
                    event_ap.append(fixed.ap(s[h][mask[h]],target))
            r["event_ap"] = float(np.mean(event_ap))
            b = fixed.paired_ap(s,y,mask,idx,draws)
            np.testing.assert_allclose(b[0],r["ap"])
            bs.append(b)
            result["groups"][label][k] = r
            print(k,label,r["ap"],r["hits"],flush=True)
        boot[k] = np.mean(bs,axis=0)
        avg = {m:float(np.mean([v[k][m] for v in result["groups"].values()])) for m in r}
        if k in selected:
            avg["ci"] = {c:np.nanpercentile((boot[k]-boot[c])[1:],[2.5,97.5]).tolist() for c in MODELS}
        result["summary"][k] = avg
        (ROOT/"replay.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
