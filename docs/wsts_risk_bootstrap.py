"""Exact tied-score AP for paired event resamples of the H1 additional 2023 cohort."""
import json
import numpy as np
from .wsts_risk_head import OUT, SEEDS, correct


def resample(s, y, mask, ids, draws):
    thresholds = np.unique(-s[mask & (y==1)])
    total, hit, freq = [], [], []
    for i in range(draws.shape[1]):
        subset = ids==i
        a = -s[subset][mask[subset]]
        b = a[y[subset][mask[subset]]==1]
        total.append(np.searchsorted(np.sort(a),thresholds,side="right"))
        hit.append(np.searchsorted(np.sort(b),thresholds,side="right"))
        freq.append(np.diff(np.r_[0,hit[-1]]))
    tp = draws @ np.array(hit,float)
    n = draws @ np.array(total,float)
    delta = draws @ np.array(freq,float)
    return (delta * tp / np.maximum(n,1)).sum(1) / np.where(tp[:,-1]>0,tp[:,-1],np.nan)


def main():
    report = json.loads((OUT/"summary.json").read_text())
    split = report["splits"]["2023_remaining"]
    samples = {k:[] for k in split["mean"]}
    for seed in SEEDS:
        with np.load(OUT/f"paired_{seed}.npz") as d:
            _,ids = np.unique(d["events"],return_inverse=True)
            n = ids.max()+1
            draws = np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
            for k in samples:
                s = d["score"] if k=="base" else correct(d["score"],d["mask"],d[k],report["weights"][k])
                samples[k].append(resample(s,d["y"],d["mask"],ids,draws))
    means = {k:np.mean(v,axis=0) for k,v in samples.items()}
    for k,v in means.items():
        assert abs(v[0]-split["mean"][k]["ap"])<1e-10
    stats = {}
    for k in ("simple","risk"):
        delta = (means[k]-means["base"])[1:]
        stats[k] = dict(delta=float(means[k][0]-means["base"][0]),ci95=np.nanpercentile(delta,[2.5,97.5]).tolist(),
                        undefined=int(np.isnan(delta).sum()))
    split["paired_event_bootstrap_2000"] = stats
    print(stats)
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
