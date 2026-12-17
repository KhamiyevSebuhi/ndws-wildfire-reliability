"""H2: distribute predicted far detection count over frozen U-Net localization scores."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import xlogy

from .final_benchmark import (CONTROL, MODEL, SEEDS, DATA_2016, DATA_2022, DATA_2023,
    NEW_2023, WIND, load_experiment_windows, rank_metrics, average_precision, verify_sample)
from .wsts_risk_head import features, target
from .wsts_risk_bootstrap import resample
from .wsts_temporal_pilot import describe
from .wsts_wind_transfer import SOURCE_SETS, EXPANSION_SET

OUT = Path("runs/wsts_count_head")
PENALTIES = (0.1, 1., 10., 100.)


def fit(x, y, penalty):
    mu, sd = x.mean(0), x.std(0).clip(1e-6)
    z = (x-mu)/sd
    def objective(w):
        eta = z @ w[:-1] + w[-1]
        rate = np.exp(eta)
        err = rate-y
        return ((rate-y*eta).mean()+penalty*(w[:-1]@w[:-1])/2,
                np.r_[z.T@err/len(y)+penalty*w[:-1],err.mean()])
    result = minimize(objective, np.r_[np.zeros(x.shape[1]),np.log(y.mean())],
                      jac=True, method="L-BFGS-B", options={"maxiter":1000})
    if not result.success:
        raise RuntimeError(result.message)
    return mu, sd, result.x


def estimate(head, x, area):
    mu, sd, w = head
    return np.exp(np.minimum((x-mu)/sd @ w[:-1]+w[-1],np.log(np.maximum(area,1))))


def train_head(x, y, events, area):
    groups, ids = np.unique(events,return_inverse=True)
    folds = np.random.default_rng(42).permutation(len(groups))[ids] % 5
    losses = []
    for penalty in PENALTIES:
        oof = np.empty(len(y))
        for i in range(5):
            test = folds==i
            h = fit(x[~test],y[~test],penalty)
            oof[test] = estimate(h,x[test],area[test])
        losses.append(float(2*np.mean(xlogy(y,y/oof)-y+oof)))
    best = PENALTIES[np.argmin(losses)]
    return fit(x,y,best), dict(deviances=losses,penalty=best)


def distribute(s, mask, count):
    mass = (s*mask).sum((1,2),dtype=float)
    if np.any(mass<=0):
        raise ValueError("Expected nonempty far region with positive score mass")
    out = np.where(mask,s*(count/mass)[:,None,None],s)
    np.testing.assert_allclose((out*mask).sum((1,2)),count)
    return out


def evaluate(data, models, heads, bootstrap):
    mask,_ = target(data)
    _,y,events = data
    counts = ((y==1)&mask).sum((1,2))
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    groups,ids = np.unique(events,return_inverse=True)
    n = len(groups)
    draws = np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    rows, samples = [], {}
    for seed,model in models.items():
        s, f = features(model,data)
        pred = estimate(heads[seed],f["risk"],mask.sum((1,2)))
        row = dict(seed=seed, predicted_mean=float(pred.mean()),mae=float(abs(pred-counts).mean()))
        for k,a in (("base",s),("unit",distribute(s,mask,np.ones(len(y)))),
                    ("count",distribute(s,mask,pred))):
            row[k] = rank_metrics(a,y,mask,order)
            row[k]["all_new"] = average_precision(a[y!=-1],y[y!=-1]==1)
            if bootstrap:
                v = resample(a,y,mask,ids,draws)
                np.testing.assert_allclose(v[0],row[k]["ap"])
                samples.setdefault(k,[]).append(v[1:])
        rows.append(row)
    means = {k:{m:float(np.mean([r[k][m] for r in rows])) for m in rows[0][k]}
             for k in ("base","unit","count")}
    out = dict(data=describe(data),actual_mean=float(counts.mean()),seeds=rows,mean=means)
    if bootstrap:
        for k in ("base","unit"):
            d = np.mean(samples["count"],0)-np.mean(samples[k],0)
            out["count_minus_"+k] = dict(ci95=np.nanpercentile(d,[2.5,97.5]).tolist(),
                                         undefined=int(np.isnan(d).sum()))
    return out


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    sets = [load_experiment_windows(years,n,data_dir=d) for d,years,n in (*SOURCE_SETS,EXPANSION_SET)]
    train = tuple(np.concatenate(parts) for parts in zip(*sets))
    del sets
    assert describe(train)==json.loads((CONTROL/"summary.json").read_text())["train"]
    mask,_ = target(train)
    counts = ((train[1]==1)&mask).sum((1,2))
    models,heads = {},{}
    report = dict(train=describe(train),penalties=PENALTIES,cv={},splits={})
    for seed in SEEDS:
        model = MODEL().cuda().eval().requires_grad_(False)
        model.load_state_dict(torch.load(CONTROL/"5_day"/f"seed_{seed}"/"5_day.pt",map_location="cpu",weights_only=True))
        models[seed] = model
        _,f = features(model,train)
        heads[seed],cv = train_head(f["risk"],counts,train[2],mask.sum((1,2)))
        report["cv"][seed] = cv
        mu,sd,w = heads[seed]
        np.savez(OUT/f"count_{seed}.npz",mu=mu,sd=sd,w=w)
        print(seed,cv,flush=True)
    del train
    verify_sample()
    ref = json.loads(Path("docs/wsts_window_audit.json").read_text())
    cases = {"validation":(None,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    for name,(folder,wind,year) in cases.items():
        n = 12 if folder is None else len(list(folder.glob(f"{year}_fire_*.npz")))
        data = load_experiment_windows((year,),n,data_dir=folder,wind_dir=wind)
        split = evaluate(data,models,heads,name=="2023_remaining")
        if name!="validation":
            for k,field in (("base","pooled"),("unit","unit")):
                np.testing.assert_allclose(split["mean"][k]["ap"],ref[name]["unet"][field],atol=1e-8)
        report["splits"][name] = split
        print(name,{k:v["ap"] for k,v in split["mean"].items()},flush=True)
        del data
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
