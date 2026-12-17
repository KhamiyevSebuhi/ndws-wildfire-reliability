"""Diagnostic comparing chosen checkpoints with the last weights of the same recipe."""
import json
import numpy as np
import torch
from .wsts_v1_regularization_eval import (OUT, SEEDS, GraphUNet, DEVICE, load, DATA, WIND,
    prepare, rank_metrics, average_precision, DATA_2016, DATA_2022, DATA_2023, NEW_2023, predict)


def main():
    recipes = json.loads((OUT/"recipes.json").read_text())
    choice = json.loads((OUT/"selection.json").read_text())["winner"]
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    results = {}
    model = GraphUNet().to(DEVICE)
    for name,(folder,wind,year) in cases.items():
        n = 12 if name=="validation" else len(list(folder.glob(f"{year}_fire_*.npz")))
        loader,y,mask = prepare(load(folder,(year,),n,wind))
        scores = np.zeros(y.shape,dtype=float)
        for seed in SEEDS:
            step = recipes[choice]["seeds"][str(seed)]["stopped"]
            path = OUT/choice/f"seed_{seed}"/f"step_{step}.pt"
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            scores += predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
        scores /= len(SEEDS)
        results[name] = rank_metrics(scores,y,mask,np.random.default_rng(42).permutation(int(mask.sum())))
        results[name]["all_new"] = average_precision(scores[y!=-1],y[y!=-1]==1)
    (OUT/"selected_last.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
