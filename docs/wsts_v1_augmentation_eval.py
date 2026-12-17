"""Evaluate two mild training augmentations on unmodified development windows."""
import json
import numpy as np
import torch
from .wsts_v1_augmentation import OUT, CONTROL, SEEDS
from .wsts_v1_regularization_eval import (GraphUNet, DEVICE, load, DATA, WIND, prepare,
    rank_metrics, average_precision, DATA_2016, DATA_2022, DATA_2023, NEW_2023, predict, resample)


def evaluate(name,folder,wind,year,report,*,output=OUT,factory=GraphUNet):
    n = 12 if name=="validation" else len(list(folder.glob(f"{year}_fire_*.npz")))
    data = load(folder,(year,),n,wind)
    loader,y,mask = prepare(data)
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    groups,ids = np.unique(data[2],return_inverse=True)
    ng = len(groups)
    draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
    results,boots = {},{}
    for key,meta in {"control":report["control"],**report["variants"]}.items():
        model = (GraphUNet if key=='control' else factory)().to(DEVICE)
        scores = np.zeros_like(y,dtype=np.float64)
        single = []
        root = CONTROL/"dropout" if key=="control" else output/key
        for seed in SEEDS:
            path = root/f"seed_{seed}"/"best.pt"
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            s = predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
            assert s.shape == y.shape and np.isfinite(s).all()
            single.append(average_precision(s[mask],y[mask]==1))
            scores += s
        scores /= len(SEEDS)
        metrics = rank_metrics(scores,y,mask,order)
        metrics["all_new"] = average_precision(scores[y!=-1],y[y!=-1]==1)
        metrics["individual_ap"] = single
        results[key] = metrics
        if name=="validation":
            np.testing.assert_allclose(metrics["ap"],meta["validation"]["ap"],atol=1e-8)
        if key=="control":
            ref = json.loads((CONTROL/"evaluation.json").read_text())[name]["dropout"]
            np.testing.assert_allclose(metrics["ap"],ref["ap"],atol=1e-8)
        if name=="2023_remaining":
            assert len(y)==191 and (y[mask]==1).sum()==877
            b = resample(scores,y,mask,ids,draws)
            np.testing.assert_allclose(b[0],metrics["ap"])
            boots[key] = b[1:]
    print(name,{key:round(v["ap"],6) for key,v in results.items()},flush=True)
    if boots:
        for k in report["variants"]:
            delta = boots[k]-boots["control"]
            results[k]["difference_ci95"] = np.nanpercentile(delta,[2.5,97.5]).tolist()
            results[k]["undefined"] = int(np.isnan(delta).sum())
    return results


def evaluate_all(output,factory=GraphUNet):
    training = json.loads((output/"training.json").read_text())
    print("Validation selection",training["winner"])
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    results = {name:evaluate(name,*case,training,output=output,factory=factory) for name,case in cases.items()}
    (output/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    evaluate_all(OUT)
