"""Evaluate H3 and control on paired windows under both distance definitions."""
import json
from pathlib import Path

import numpy as np

from .wsts_full_distance import (OUT, CONTROL, SEEDS, STEPS, DATA, DATA_2016, DATA_2022,
    DATA_2023, NEW_2023, WIND, verify_sample, infer, load, describe, far_mask, past_fire,
    rank_metrics, average_precision, resample)


def evaluate(name, folder, wind, year, n):
    base = load(folder,(year,),n,wind,False)
    full = load(folder,(year,),n,wind,True)
    x,y,events = base
    z = full[0]
    assert np.array_equal(y,full[1]) and np.array_equal(events,full[2])
    assert all(np.array_equal(x[:,i],z[:,i]) for i in range(x.shape[1]) if i!=1)
    assert (z[:,1]>=x[:,1]).all()
    primary = far_mask(base) & ~past_fire(base)
    masks = {"primary":primary, "strict":primary & far_mask(full)}
    changed = (z[:,1]>x[:,1]) & primary
    report = dict(data=describe(base),changed=int(changed.sum()),
                  changed_fire=int((changed & (y==1)).sum()),seeds=[])
    orders = {}
    for k,m in masks.items():
        orders[k] = np.random.default_rng(42).permutation(int(m.sum()))
        report[k] = dict(pixels=int(m.sum()), positives=int((y[m]==1).sum()),
                         distance_base=average_precision(x[:,1][m],y[m]==1),
                         distance_full=average_precision(z[:,1][m],y[m]==1))
    if name=="2023_remaining":
        assert [report[k]["positives"] for k in masks]==[877,867]
        groups,ids = np.unique(events,return_inverse=True)
        ng = len(groups)
        draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
    samples = {k:[] for k in masks}
    for seed in SEEDS:
        row = {"seed":seed}
        for variant,data,root in (("base",base,CONTROL/"5_day"),("full",full,OUT)):
            s = infer(data,root/f"seed_{seed}")
            assert s.shape==y.shape and np.isfinite(s).all()
            row[variant] = {"all_new":average_precision(s[y!=-1],y[y!=-1]==1)}
            for k,m in masks.items():
                metrics = rank_metrics(s,y,m,orders[k])
                row[variant][k] = metrics
                if name=="2023_remaining":
                    boot = resample(s,y,m,ids,draws)
                    np.testing.assert_allclose(boot[0],metrics["ap"])
                    samples[k].append(boot[1:])
        report["seeds"].append(row)
    for variant in ("base","full"):
        rows = [r[variant] for r in report["seeds"]]
        report[variant] = {"all_new":float(np.mean([r["all_new"] for r in rows]))}
        for k in masks:
            report[variant][k] = {metric:float(np.mean([r[k][metric] for r in rows]))
                                  for metric in rows[0][k]}
    if name!="validation":
        ref = json.loads(Path("results/final_model_benchmark/summary.json").read_text())["wsts"]["splits"][name]
        np.testing.assert_allclose(report["base"]["primary"]["ap"],ref["mean"]["primary"]["ap"],atol=1e-8)
    for k,v in samples.items():
        if v:
            d = np.mean(np.array(v)[1::2]-np.array(v)[::2],axis=0)
            report[k]["paired_bootstrap_2000"] = dict(ci95=np.nanpercentile(d,[2.5,97.5]).tolist(),
                                                       undefined=int(np.isnan(d).sum()))
    print(name,[[report[a][k]["ap"] for a in ("base","full")] for k in masks],flush=True)
    return report


def main():
    verify_sample()
    out = dict(training=json.loads((OUT/"training.json").read_text()),steps=STEPS,splits={})
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    for name,(folder,wind,year) in cases.items():
        n = 12 if name=="validation" else len(list(folder.glob(f"{year}_fire_*.npz")))
        out["splits"][name] = evaluate(name,folder,wind,year,n)
    (OUT/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
