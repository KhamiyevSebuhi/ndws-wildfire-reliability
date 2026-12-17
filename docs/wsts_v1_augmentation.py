"""Low-rate V1 transforms, restricted to training draws."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from .wsts_fetch_hours import CACHE
from .wsts_temporal_pilot import load_windows, tensors
from .wsts_v1_regularization import (OUT as CONTROL, SEEDS, RECIPES, fit, combine,
                                     datasets, SOURCE_SETS, EXPANSION_SET, WIND)

OUT = Path("runs/wsts_v1_augmentation")
RATE = .25


def reflect(x,y):
    """Flip the width axis for every date and negate only column wind."""
    out = x.flip(-1)
    out[7].neg_()
    return out,y.flip(-1)


class TrainViews(Dataset):
    def __init__(self,original,seed,alternative=None):
        self.original = original
        self.alternative = alternative
        self.rng = np.random.default_rng(seed+10000)
        self.used = self.draws = 0

    def __len__(self):
        return len(self.original)

    def __getitem__(self,i):
        self.draws += 1
        if self.rng.random() >= RATE:
            return self.original[i]
        self.used += 1
        if self.alternative is not None:
            return self.alternative[i]
        return reflect(*self.original[i])


def shifted(original):
    rng = np.random.default_rng(2026)
    alternatives = []
    for folder,years,n in (*SOURCE_SETS,EXPANSION_SET):
        a = load_windows(years,n,data_dir=folder,wind_dir=WIND,hour_dir=CACHE,crop_rng=rng)
        base = load_windows(years,n,data_dir=folder,wind_dir=WIND,hour_dir=CACHE)
        np.testing.assert_array_equal(a[2],base[2])
        np.testing.assert_array_equal(a[0][:,0].sum((1,2)),base[0][:,0].sum((1,2)))
        alternatives.append(a)
    x,y = (np.concatenate([a[j] for a in alternatives]) for j in (0,1))
    assert len(x)==len(original)
    assert np.array_equal(x[:,0]==1,y==-1)
    changed = int((x[:,0]!=original.tensors[0][:,0].numpy()).any((1,2)).sum())
    return tensors(x,y,5),changed


def main():
    train,val = datasets()
    control = json.loads((CONTROL/"recipes.json").read_text())["dropout"]
    report = {"rate":RATE,"control":control,"variants":{}}
    alternative = None
    for mode in ("horizontal","shift"):
        if mode=="shift":
            alternative,report["shifted_windows"] = shifted(train[0].dataset)
        folder = OUT/mode
        rows = {}
        for seed in SEEDS:
            views = TrainViews(train[0].dataset,seed,alternative)
            rows[seed] = fit(train,val,seed,RECIPES["dropout"],folder/f"seed_{seed}",training_dataset=views)
            rows[seed].update(draws=views.draws,requested=views.used)
        scores = combine(rows,folder,val)
        print(mode,scores,flush=True)
        report["variants"][mode] = dict(seeds=rows,validation=scores)
        (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    candidates = {"control":control,**report["variants"]}
    report["winner"] = max(candidates,key=lambda k:candidates[k]["validation"]["ap"])
    (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
