"""H4. Input-day detection hour in the spare U-Net channel, with a shuffled control."""
import json
from pathlib import Path

import numpy as np

from .wsts_fetch_hours import CACHE
from .wsts_full_distance import (
    CONTROL, MODEL, SEEDS, STEPS, DATA, DATA_2016, DATA_2022, DATA_2023, NEW_2023,
    WIND, verify_sample, far_mask, past_fire, rank_metrics, average_precision, resample,
    describe, infer, load_windows, train_variant, DEVICE, SOURCE_SETS, EXPANSION_SET,
)

OUT = Path("runs/wsts_detection_hour")
VARIANTS = ("hour", "shuffle")


def load(folder, years, n, wind=WIND):
    data = load_windows(years, n, data_dir=folder, wind_dir=wind, hour_dir=CACHE)
    x = data[0]
    assert x.shape[1] == 10 and not x[:, 9][x[:, 0] == 0].any()
    return data


def permute(x):
    """Keep the observed hour histogram and the current mask within every window."""
    rng = np.random.default_rng(314159)
    for window in x:
        active = window[0] == 1
        window[9, active] = rng.permutation(window[9, active])


def audit(data):
    x = data[0]
    return dict(**describe(data),
                active_hour_histogram=np.bincount(np.rint(24*x[:,9][x[:,0]==1]).astype(int),minlength=24).tolist(),
                mixed_hours=sum(int(np.unique(a[9][a[0]==1]).size > 1) for a in x))


def train():
    parts = [load(*args) for args in (*SOURCE_SETS, EXPANSION_SET)]
    training = tuple(np.concatenate(a) for a in zip(*parts))
    del parts
    validation = load(DATA,(2018,),12)
    assert describe(training) == json.loads((CONTROL/"summary.json").read_text())["train"]
    for mode in VARIANTS:
        if mode == "shuffle":
            permute(training[0])
            permute(validation[0])
        for seed in SEEDS:
            dest = OUT/mode/f"seed_{seed}"
            dest.mkdir(exist_ok=True,parents=True)
            print(mode,seed,flush=True)
            train_variant(5,training,validation,DEVICE,seed=seed,out=dest,max_steps=STEPS,model_factory=MODEL)
    return audit(training)


def evaluate(name, folder, wind, year):
    n = 12 if name=="validation" else len(list(folder.glob(f"{year}_fire_*.npz")))
    data = load(folder,(year,),n,wind)
    x,y,events = data
    mask = far_mask(data) & ~past_fire(data)
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    report = dict(data=audit(data),pixels=int(mask.sum()),positives=int((y[mask]==1).sum()),
                  seeds=[{"seed":s} for s in SEEDS],mean={})
    groups,ids = np.unique(events,return_inverse=True)
    ng = len(groups)
    draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
    samples = {}
    true_hour = x[:,9].copy()
    for mode in ("base",*VARIANTS):
        x[:,9] = 0 if mode=="base" else true_hour
        if mode=="shuffle":
            permute(x)
        root = CONTROL/"5_day" if mode=="base" else OUT/mode
        for row in report["seeds"]:
            scores = infer(data,root/f"seed_{row['seed']}")
            assert scores.shape==y.shape and np.isfinite(scores).all()
            row[mode] = rank_metrics(scores,y,mask,order)
            row[mode]["all_new"] = average_precision(scores[y!=-1],y[y!=-1]==1)
            if name=="2023_remaining":
                boot = resample(scores,y,mask,ids,draws)
                np.testing.assert_allclose(boot[0],row[mode]["ap"])
                samples.setdefault(mode,[]).append(boot[1:])
        report["mean"][mode] = {k:float(np.mean([r[mode][k] for r in report["seeds"]]))
                                for k in report["seeds"][0][mode]}
    if name!="validation":
        ref = json.loads(Path("results/final_model_benchmark/summary.json").read_text())["wsts"]["splits"][name]
        np.testing.assert_allclose(report["mean"]["base"]["ap"],ref["mean"]["primary"]["ap"],atol=1e-8)
    if samples:
        assert report["positives"]==877 and len(y)==191
        for k in ("base","shuffle"):
            d = np.mean(samples["hour"],0)-np.mean(samples[k],0)
            report["hour_minus_"+k] = dict(ci95=np.nanpercentile(d,[2.5,97.5]).tolist(),
                                            undefined=int(np.isnan(d).sum()))
    print(name,{k:v["ap"] for k,v in report["mean"].items()},flush=True)
    return report


def main():
    verify_sample()
    report = dict(training=train(),steps=STEPS,splits={})
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    for name,args in cases.items():
        report["splits"][name] = evaluate(name,*args)
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
