"""Evaluate regularization only after validation selection. Leave additional 2022 unused."""
import json
import numpy as np
import torch

from .wsts_v1_regularization import OUT, SEEDS, GraphUNet, DEVICE, load, DATA, WIND, prepare, rank_metrics, average_precision
from .wsts_full_distance import DATA_2016, DATA_2022, DATA_2023, NEW_2023, predict, resample
from .wsts_hour_graph import OUT as OLD


def evaluate(name,folder,wind,year,recipes,chosen):
    n = 12 if name=="validation" else len(list(folder.glob(f"{year}_fire_*.npz")))
    data = load(folder,(year,),n,wind)
    loader,y,mask = prepare(data)
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    groups,ids = np.unique(data[2],return_inverse=True)
    n = len(groups)
    draws = np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    model = GraphUNet().to(DEVICE)
    results,boots = {},{}
    for key in ("original_680","fixed_last",*recipes):
        scores = np.zeros_like(y,dtype=np.float64)
        single = []
        for seed in SEEDS:
            if key=="original_680":
                path = OLD/"graph"/f"seed_{seed}"/"5_day.pt"
            elif key=="fixed_last":
                step = recipes["fixed"]["seeds"][str(seed)]["stopped"]
                path = OUT/"fixed"/f"seed_{seed}"/f"step_{step}.pt"
            else:
                path = OUT/key/f"seed_{seed}"/"best.pt"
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
        if name=="validation" and key in recipes:
            np.testing.assert_allclose(metrics["ap"], recipes[key]["validation"]["ap"],atol=1e-8)
        if name=="2023_remaining" and key in ("original_680","fixed",chosen):
            b = resample(scores,y,mask,ids,draws)
            np.testing.assert_allclose(b[0],metrics["ap"])
            boots[key] = b[1:]
    print(name,{key:round(v["ap"],6) for key,v in results.items()},flush=True)
    for ref in ("original_680","fixed"):
        if boots and ref!=chosen:
            delta = boots[chosen]-boots[ref]
            results["selected_minus_"+ref] = dict(ci95=np.nanpercentile(delta,[2.5,97.5]).tolist(),
                                                   undefined=int(np.isnan(delta).sum()))
    return results


if __name__=="__main__":
    recipes = json.loads((OUT/"recipes.json").read_text())
    choice = json.loads((OUT/"selection.json").read_text())["winner"]
    assert choice==max(recipes,key=lambda k:recipes[k]["validation"]["ap"])
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    results = {name:evaluate(name,*case,recipes,choice) for name,case in cases.items()}
    (OUT/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))
