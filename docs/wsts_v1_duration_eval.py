"""Evaluate duration checkpoints after locking the choice on validation."""
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from .wsts_v1_duration import OUT, SEEDS, GraphUNet, DEVICE, CANDIDATES, load, tensors, rank_metrics, average_precision
from .wsts_full_distance import DATA_2016, DATA_2022, DATA_2023, NEW_2023, WIND, predict, far_mask, past_fire
from .wsts_v1_holdout import FRESH, verify
from .wsts_v1_ensemble import OUT as PREVIOUS


def evaluate(name, folder, wind, year, selected):
    n = len(list(folder.glob(f"{year}_fire_*.npz")))
    data = load(folder,(year,),n,wind)
    x,y,_ = data
    mask = far_mask(data) & ~past_fire(data)
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    loader = DataLoader(tensors(x,y,5),batch_size=8)
    prior = json.loads((PREVIOUS/"summary.json").read_text())["splits"][name]
    assert (int(mask.sum()),int((y[mask]==1).sum())) == (prior["pixels"],prior["positives"])
    results = {"previous_680":prior["graph"]["ap"]}
    model = GraphUNet().to(DEVICE)
    for step in (sorted({680,selected}) if name=="2022_fresh" else CANDIDATES):
        total = np.zeros(y.shape,dtype=np.float64)
        for seed in SEEDS:
            path = OUT/f"seed_{seed}"/f"step_{step}.pt"
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            total += predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
        scores = total/len(SEEDS)
        assert np.isfinite(scores).all()
        row = rank_metrics(scores,y,mask,order)
        row["all_new"] = average_precision(scores[y!=-1],y[y!=-1]==1)
        results[str(step)] = row
        print(name,step,row["ap"],flush=True)
    return results


if __name__=="__main__":
    verify()
    decision = json.loads((OUT/"summary.json").read_text())
    selected = decision["selected"]
    assert selected == max(CANDIDATES,key=lambda t:decision["summary"][str(t)]["ensemble"]["ap"])
    report = dict(selected=selected,splits={})
    cases = {"2023_remaining":(NEW_2023,NEW_2023,2023),"2023_original":(DATA_2023,DATA_2023,2023),
             "2022":(DATA_2022,WIND,2022),"2016":(DATA_2016,DATA_2016,2016),
             "2022_fresh":(FRESH,FRESH,2022)}
    for name,args in cases.items():
        report["splits"][name] = evaluate(name,*args,selected)
    (OUT/"duration_eval.json").write_text(json.dumps(report,indent=2,allow_nan=False))
