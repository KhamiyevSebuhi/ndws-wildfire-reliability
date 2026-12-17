"""Compare the frozen V1 against matched U-Nets, with paired event bootstrap."""
import argparse
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from .wsts_v1_replication import OUT, EXTRA, OLD, GraphUNet, load
from .wsts_v1_holdout import FRESH, verify
from .wsts_full_distance import (CONTROL, MODEL, SEEDS, STEPS, DATA, DATA_2016, DATA_2022,
    DATA_2023, NEW_2023, WIND, describe, far_mask, past_fire, rank_metrics, average_precision,
    resample, DEVICE, tensors, predict)


def score(data, seed, mode):
    if seed in EXTRA:
        folder = OUT/mode
    else:
        folder = CONTROL/"5_day" if mode=="base" else OLD/"graph"
    net = (MODEL() if mode=="base" else GraphUNet()).to(DEVICE)
    state = torch.load(folder/f"seed_{seed}"/"5_day.pt",map_location="cpu",weights_only=True)
    net.load_state_dict(state)
    loader = DataLoader(tensors(*data[:2],5),batch_size=8)
    return predict(net,loader,DEVICE,torch.cuda.is_bf16_supported())


def summarize(rows):
    out = {}
    for mode in ("base","graph"):
        out[mode] = {k:float(np.mean([r[mode][k] for r in rows])) for k in rows[0][mode]}
    out["wins"] = sum(int(r["graph"]["ap"]>r["base"]["ap"]) for r in rows)
    out["delta"] = out["graph"]["ap"]-out["base"]["ap"]
    out["relative_pct"] = 100*out["delta"]/out["base"]["ap"]
    return out


def evaluate(name, folder, wind, year):
    n = 12 if name=="validation" else len(list(folder.glob(f"{year}_fire_*.npz")))
    data = load(folder,(year,),n,wind)
    x,y,events = data
    hour = x[:,9].copy()
    mask = far_mask(data) & ~past_fire(data)
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    groups,ids = np.unique(events,return_inverse=True)
    ng = len(groups)
    draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
    rows = []
    report = dict(data=describe(data), pixels=int(mask.sum()), positives=int((y[mask]==1).sum()),
                  distance=rank_metrics(x[:,1],y,mask,order),seeds=rows)
    boot = []
    for seed in (*SEEDS,*EXTRA):
        row = {"seed":seed}
        pair = []
        for mode in ("base","graph"):
            x[:,9] = 0 if mode=="base" else hour
            s = score(data,seed,mode)
            assert np.isfinite(s).all() and s.shape==y.shape
            row[mode] = rank_metrics(s,y,mask,order)
            row[mode]["all_new"] = average_precision(s[y!=-1],y[y!=-1]==1)
            if name in ("2023_remaining","2022_fresh"):
                b = resample(s,y,mask,ids,draws)
                np.testing.assert_allclose(b[0],row[mode]["ap"])
                pair.append(b[1:])
        if pair:
            boot.append(pair[1]-pair[0])
        rows.append(row)
    for label,subset in (("original",rows[:3]),("extra",rows[3:]),("combined",rows)):
        report[label] = summarize(subset)
    if name!="2022_fresh":
        ref = json.loads((OLD/"summary.json").read_text())["splits"][name]["mean"]
        for mode in ("base","graph"):
            np.testing.assert_allclose(report["original"][mode]["ap"],ref[mode]["ap"],atol=1e-8)
    if boot:
        d = np.mean(boot,axis=0)
        report["paired_ci95"] = np.nanpercentile(d,[2.5,97.5]).tolist()
        report["undefined"] = int(np.isnan(d).sum())
    print(name,report["data"],report["positives"],report["extra"]["relative_pct"],
          report["combined"]["relative_pct"],flush=True)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh",action="store_true")
    fresh = parser.parse_args().fresh
    report = dict(training=json.loads((OUT/"training.json").read_text()),steps=STEPS,splits={})
    if fresh:
        report["manifest"] = verify()
        cases = {"2022_fresh":(FRESH,FRESH,2022)}
    else:
        cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
                 "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
                 "2016":(DATA_2016,DATA_2016,2016)}
    for name,args in cases.items():
        report["splits"][name] = evaluate(name,*args)
    dest = OUT/("fresh.json" if fresh else "summary.json")
    dest.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
