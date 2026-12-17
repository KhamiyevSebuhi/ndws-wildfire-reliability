"""Evaluate V1 variants on paired primary masks."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .wsts_v1_variants import OUT, MODES, GraphUNet, load
from .wsts_hour_graph import OUT as V1
from .wsts_full_distance import (CONTROL, MODEL, SEEDS, STEPS, DATA, DATA_2016, DATA_2022,
    DATA_2023, NEW_2023, WIND, verify_sample, infer, describe, far_mask, past_fire,
    rank_metrics, average_precision, resample, DEVICE, tensors, predict)


def evaluate(name, folder, wind, year, *, modes=MODES, model_factory=GraphUNet, output=OUT):
    n = 12 if name=="validation" else len(list(folder.glob(f"{year}_fire_*.npz")))
    data = load(folder,(year,),n,wind)
    x,y,events = data
    assert x[:,9].any()
    mask = far_mask(data) & ~past_fire(data)
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    report = dict(data=describe(data),pixels=int(mask.sum()),positives=int((y[mask]==1).sum()),
                  seeds=[{"seed":s} for s in SEEDS],mean={})
    groups,ids = np.unique(events,return_inverse=True)
    ng = len(groups)
    draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
    samples = {}
    loader = DataLoader(tensors(x,y,5),batch_size=8)
    for mode in ("graph",*modes):
        for row in report["seeds"]:
            seed = row["seed"]
            model = model_factory(mode).to(DEVICE)
            root = V1 if mode=="graph" else output
            checkpoint = root/mode/f"seed_{seed}"/"5_day.pt"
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
    ref = json.loads((V1/"summary.json").read_text())["splits"][name]["mean"]["graph"]
    np.testing.assert_allclose(report["mean"]["graph"]["ap"],ref["ap"],atol=1e-8)
    if samples:
        assert report["positives"]==877 and len(y)==191
        for k in modes:
            d = np.mean(samples[k],0)-np.mean(samples["graph"],0)
            report[k+"_minus_graph"] = dict(ci95=np.nanpercentile(d,[2.5,97.5]).tolist(),
                                             undefined=int(np.isnan(d).sum()))
    print(name,{k:v["ap"] for k,v in report["mean"].items()},flush=True)
    return report


def main(*, modes=MODES, model_factory=GraphUNet, output=OUT):
    verify_sample()
    counts = {k:sum(p.numel() for p in m.parameters()) for k,m in
              [("graph",GraphUNet()),*((mode,model_factory(mode)) for mode in modes)]}
    report = dict(training=json.loads((output/"training.json").read_text()),steps=STEPS,parameters=counts,splits={})
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    for name,args in cases.items():
        report["splits"][name] = evaluate(name,*args,modes=modes,model_factory=model_factory,output=output)
    (output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
