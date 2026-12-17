"""Matched score-map ensembles, with event resampling on the 191 windows."""
import json
import numpy as np
import torch
from .wsts_band_regularization import OUT, SOURCE, CONFIGS, GROUPS, root, BandGraph
from .wsts_v1_regularization_eval import (DEVICE, load, DATA, WIND, prepare, rank_metrics,
    average_precision, DATA_2016, DATA_2022, DATA_2023, NEW_2023, predict, resample)


def assess(name,directory,wind,year,training):
    n = 12 if name=="validation" else len(list(directory.glob(f"{year}_fire_*.npz")))
    data = load(directory,(year,),n,wind)
    loader,y,mask = prepare(data)
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    groups,ids = np.unique(data[2],return_inverse=True)
    ng = len(groups)
    draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
    results = {g:{} for g in (*GROUPS,"six")}
    boots = {}
    model = BandGraph().to(DEVICE)
    for key in CONFIGS:
        sums = {g:np.zeros_like(y,dtype=float) for g in GROUPS}
        for group,seeds in GROUPS.items():
            for seed in seeds:
                path = root(key,seed)/f"seed_{seed}"
                if name=="validation":
                    step = training[group][key]["seeds"][str(seed)]["selected"]
                    s = np.load(path/f"val_{step}.npy")
                else:
                    model.load_state_dict(torch.load(path/"best.pt",map_location="cpu",weights_only=True))
                    s = predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
                assert s.shape==y.shape and np.isfinite(s).all()
                sums[group] += s
        sums["six"] = sums["original"]+sums["replication"]
        for group,total in sums.items():
            s = total/(6 if group=="six" else 3)
            metrics = rank_metrics(s,y,mask,order)
            metrics["all_new"] = average_precision(s[y!=-1],y[y!=-1]==1)
            if group=="original" and key=="control":
                ref = json.loads((SOURCE/"evaluation.json").read_text())[name]["bands_960_drop25"]
                np.testing.assert_allclose(metrics["ap"],ref["ap"],atol=1e-8)
            if name=="validation" and group!="six":
                np.testing.assert_allclose(metrics["ap"],training[group][key]["validation"]["ap"],atol=1e-8)
            if name=="2023_remaining":
                assert len(y)==191 and (y[mask]==1).sum()==877
                b = resample(s,y,mask,ids,draws)
                np.testing.assert_allclose(b[0],metrics["ap"])
                if key=="control":
                    boots[group] = b[1:]
                else:
                    delta = b[1:]-boots[group]
                    metrics["ci95"] = np.nanpercentile(delta,[2.5,97.5]).tolist()
                    metrics["undefined"] = int(np.isnan(delta).sum())
            results[group][key] = metrics
    print(name,{k:[round(v["ap"],6) for v in r.values()] for k,r in results.items()},flush=True)
    return results


if __name__=="__main__":
    training = json.loads((OUT/"training.json").read_text())
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    results = {}
    for name,case in cases.items():
        results[name] = assess(name,*case,training)
        (OUT/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))
