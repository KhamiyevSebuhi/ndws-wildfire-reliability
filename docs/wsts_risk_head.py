"""H1. Fit a frozen U-Net bottleneck presence head and a simple logistic control."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch.utils.data import DataLoader

from .final_benchmark import (CONTROL, MODEL, SEEDS, DATA_2016, DATA_2022, DATA_2023,
    NEW_2023, WIND, load_experiment_windows, far_mask, past_fire, tensors, predict,
    average_precision, rank_metrics)
from .wsts_wind_transfer import SOURCE_SETS, EXPANSION_SET
from .wsts_temporal_pilot import describe

OUT = Path("runs/wsts_risk_head")
WEIGHTS = (0., .25, .5, 1., 2.)
HEADS = ("simple", "risk")


def fit(x, y):
    mu, sd = x.mean(0), x.std(0).clip(1e-6)
    z = (x-mu)/sd
    def objective(w):
        a = z @ w[:-1] + w[-1]
        err = expit(a) - y
        loss = (np.logaddexp(0, a)-y*a).mean() + .005*(w[:-1]@w[:-1])
        return loss, np.r_[z.T@err/len(y)+.01*w[:-1],err.mean()]
    result = minimize(objective, np.zeros(x.shape[1]+1), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return mu, sd, result.x


def features(model, data):
    x,y,_ = data
    pooled = []
    def collect(_, args, out):
        a = out.float()
        pooled.append(torch.cat([a.mean((2,3)),a.amax((2,3))],1).cpu().numpy())
    hook = model.bottleneck.register_forward_hook(collect)
    try:
        s = predict(model, DataLoader(tensors(x,y,5),batch_size=8),torch.device("cuda"),
                    torch.cuda.is_bf16_supported())
    finally:
        hook.remove()
    counts = x[:,[2,3,4,5,0]].sum((2,3))
    simple = np.column_stack([counts[:,-1],np.diff(counts,axis=1),x[:,6:8].mean((2,3))])
    return s, dict(simple=simple.astype(float),risk=np.concatenate(pooled).astype(float))


def target(data):
    mask = far_mask(data) & ~past_fire(data)
    return mask, ((data[1]==1)&mask).any((1,2))


def correct(scores, mask, p, weight):
    out = scores.astype(float)
    out[mask] *= np.broadcast_to(p[:,None,None]**weight, scores.shape)[mask]
    return out


def evaluate(name, data, models, heads, weights, report):
    mask, presence = target(data)
    _, y, events = data
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    rows, grids = [], {k:[] for k in HEADS}
    cached = []
    for seed, model in models.items():
        scores, f = features(model,data)
        probs = {}
        for k in HEADS:
            mu, sd, w = heads[seed][k]
            p = expit((f[k]-mu)/sd @ w[:-1]+w[-1])
            probs[k] = p
            if name=="validation":
                grids[k].append([average_precision(correct(scores,mask,p,a)[mask],y[mask]==1)
                                  for a in WEIGHTS])
        cached.append((seed,scores,probs))
    if name=="validation":
        report["validation_grid"] = {k:np.mean(grids[k],axis=0).tolist() for k in HEADS}
        weights.update({k:WEIGHTS[np.argmax(report["validation_grid"][k])] for k in HEADS})
        print("Grid",report["validation_grid"],weights,flush=True)
    for seed,scores,probs in cached:
        row = {"seed":seed}
        for k in ("base",*HEADS):
            if k=="base":
                s = scores
            else:
                s = correct(scores,mask,probs[k],weights[k])
            m = rank_metrics(s,y,mask,order)
            m["all_new"] = average_precision(s[y!=-1],y[y!=-1]==1)
            if k!="base":
                m["presence_ap"] = average_precision(probs[k],presence)
                if weights[k]==0:
                    m["forced_half_ap"] = average_precision(correct(scores,mask,probs[k],.5)[mask],y[mask]==1)
            row[k] = m
        rows.append(row)
        if name=="2023_remaining":
            np.savez(OUT/f"paired_{seed}.npz",score=scores,mask=mask,y=y,events=events,**probs)
    means = {k:{metric:float(np.mean([r[k][metric] for r in rows])) for metric in rows[0][k]}
             for k in ("base",*HEADS)}
    if name!="validation":
        ref = json.loads(Path("results/final_model_benchmark/summary.json").read_text())["wsts"]["splits"][name]
        assert abs(ref["mean"]["primary"]["ap"]-means["base"]["ap"])<1e-7
    report["splits"][name] = dict(data=describe(data),positive_windows=int(presence.sum()),
                                  prevalence=float(presence.mean()),seeds=rows,mean=means)
    print(name,means,flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    sets = [load_experiment_windows(years,n,data_dir=d) for d,years,n in (*SOURCE_SETS,EXPANSION_SET)]
    train = tuple(np.concatenate(parts) for parts in zip(*sets))
    del sets
    assert describe(train)==json.loads((CONTROL/"summary.json").read_text())["train"]
    _,t = target(train)
    models, heads, weights = {}, {}, {}
    report = dict(training=describe(train),positive_windows=int(t.sum()),weights=weights,
                  grid=WEIGHTS, splits={})
    for seed in SEEDS:
        model = MODEL().cuda().eval().requires_grad_(False)
        model.load_state_dict(torch.load(CONTROL/"5_day"/f"seed_{seed}"/"5_day.pt",map_location="cpu",weights_only=True))
        models[seed] = model
        _,f = features(model,train)
        heads[seed] = {k:fit(f[k],t) for k in HEADS}
        for k in HEADS:
            np.savez(OUT/f"{k}_{seed}.npz",mu=heads[seed][k][0],sd=heads[seed][k][1],w=heads[seed][k][2])
        print("Fitted",seed,flush=True)
    del train
    evaluate("validation",load_experiment_windows((2018,),12),models,heads,weights,report)
    cases = {"2023_remaining":(NEW_2023,NEW_2023,2023),"2023_original":(DATA_2023,DATA_2023,2023),
             "2022":(DATA_2022,WIND,2022),"2016":(DATA_2016,DATA_2016,2016)}
    for name,(folder,wind,year) in cases.items():
        data = load_experiment_windows((year,),len(list(folder.glob(f"{year}_fire_*.npz"))),
                                       data_dir=folder,wind_dir=wind)
        evaluate(name,data,models,heads,weights,report)
        del data
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
