"""Evaluate H4 plus H6 on paired primary masks."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .wsts_hour_graph import OUT, MODES, GraphUNet, load
from .wsts_fire_graph import OUT as GRAPH
from .wsts_detection_hour import OUT as HOUR
from .wsts_full_distance import (CONTROL, MODEL, SEEDS, STEPS, DATA, DATA_2016, DATA_2022,
    DATA_2023, NEW_2023, WIND, verify_sample, infer, describe, far_mask, past_fire,
    rank_metrics, average_precision, resample, DEVICE, tensors, predict)


def evaluate(name, folder, wind, year):
    n = 12 if name=="validation" else len(list(folder.glob(f"{year}_fire_*.npz")))
    data = load(folder,(year,),n,wind)
    x,y,events = data
    hour = x[:,9].copy()
    mask = far_mask(data) & ~past_fire(data)
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    report = dict(data=describe(data),pixels=int(mask.sum()),positives=int((y[mask]==1).sum()),
                  seeds=[{"seed":s} for s in SEEDS],mean={})
    groups,ids = np.unique(events,return_inverse=True)
    ng = len(groups)
    draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
    samples = {}
    loader = DataLoader(tensors(x,y,5),batch_size=8)
    for mode in ("base","h4","h6",*MODES):
        x[:,9] = 0 if mode in ("base","h6") else hour
        for row in report["seeds"]:
            seed = row["seed"]
            if mode=="base":
                scores = infer(data,CONTROL/"5_day"/f"seed_{seed}")
            elif mode=="h4":
                scores = infer(data,HOUR/"hour"/f"seed_{seed}")
            else:
                model = GraphUNet("graph" if mode=="h6" else mode).to(DEVICE)
                root = GRAPH/"graph" if mode=="h6" else OUT/mode
                checkpoint = root/f"seed_{seed}"/"5_day.pt"
                model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
                scores = predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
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
    for key,folder_ref,variant in (("h4",HOUR,"hour"),("h6",GRAPH,"graph")):
        prev=json.loads((folder_ref/"summary.json").read_text())["splits"][name]["mean"][variant]
        np.testing.assert_allclose(report["mean"][key]["ap"],prev["ap"],atol=1e-8)
    if samples:
        assert report["positives"]==877 and len(y)==191
        for variant in MODES:
            for k in ("base","h4","h6","graph"):
                if k==variant:
                    continue
                d = np.mean(samples[variant],0)-np.mean(samples[k],0)
                report[variant+"_minus_"+k] = dict(ci95=np.nanpercentile(d,[2.5,97.5]).tolist(),
                                            undefined=int(np.isnan(d).sum()))
    print(name,{k:v["ap"] for k,v in report["mean"].items()},flush=True)
    return report


def main():
    verify_sample()
    counts = {k:sum(p.numel() for p in m.parameters()) for k,m in
              [("base",MODEL()),*((mode,GraphUNet(mode)) for mode in MODES)]}
    report = dict(training=json.loads((OUT/"training.json").read_text()),steps=STEPS,parameters=counts,splits={})
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    for name,args in cases.items():
        report["splits"][name] = evaluate(name,*args)
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
