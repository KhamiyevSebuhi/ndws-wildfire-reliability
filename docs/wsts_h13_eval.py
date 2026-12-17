"""Paired H13 evaluation on clean crops and matched H7 block draws."""
import json
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from .wsts_h13 import OUT, PARENTS, checkpoint, sweep
from .wsts_h7_eval import (CASES, DEVICE, OOF, SEEDS, NEW, BandGraph, event_folds,
                           folder, load, predict, prepare, resample, stats, training, view,
                           OUT as H7)


def score(mode, group, name, data, condition, repeat):
    file = f"{name}_{condition}_{repeat}.json"
    dest = OUT/mode/"results"/group/file
    if dest.exists():
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    parent = PARENTS[mode]
    cv = group=="cv"
    x,y,ids = data
    mask = prepare(data)[2]
    far = x[:,1]<1/16
    z,audit = view(x,condition,700001+repeat*100+list(["cv",*CASES]).index(name))
    old = json.loads((H7/"results"/group/file).read_text())
    assert audit==old["audit"]
    model = BandGraph().to(DEVICE)
    maps = {k:np.zeros(y.shape,dtype=np.float64) for k in ("archive",parent,mode)}
    for i,h in enumerate(event_folds(ids) if cv else [slice(None)]):
        batches = DataLoader(TensorDataset(torch.from_numpy(z[h]),torch.from_numpy(y[h])),batch_size=8)
        seeds = [48] if cv else (SEEDS,NEW)[int(group)]
        for seed in seeds:
            key = f"fold_{i}" if cv else f"seed_{seed}"
            archive = OOF/key if cv else folder("bands",seed)
            for k in maps:
                root = archive if k=="archive" else checkpoint(key,k)
                model.load_state_dict(torch.load(root/"best.pt",map_location="cpu",weights_only=True))
                maps[k][h] += predict(model,batches,DEVICE,torch.cuda.is_bf16_supported())
    for v in maps.values():
        v /= len(seeds)
    r = stats(maps,y,mask,far)
    if cv:
        folds = [stats({k:v[h] for k,v in maps.items()},y[h],mask[h],far[h]) for h in event_folds(ids)]
        for k in maps:
            r[k]["folds"] = [f[k]["ap"] for f in folds]
            r[k]["macro"] = float(np.mean(r[k]["folds"]))
    checks = {"archive":old["pooled"]["archive"]}
    if condition=="clean":
        root = sweep.OUT/parent if parent=="12.2" else sweep.base.OUT
        checks[parent] = json.loads((root/"results"/group/f"{name}.json").read_text())["pooled"][parent]
    for k,ref in checks.items():
        np.testing.assert_allclose(r[k]["ap"],ref["ap"],atol=1e-8)
        assert r[k]["hits"]==ref["hits"]
    order = np.random.default_rng(42).permutation(mask.sum())
    distant = order[far[mask][order]]
    budget = r["archive"]["far_alerts"]
    for k,v in maps.items():
        chosen = distant[np.argsort(-v[mask][distant],kind="stable")[:budget]]
        r[k]["fixed_far_hits"] = int((y[mask][chosen]==1).sum())
    assert r["archive"]["fixed_far_hits"]==r["archive"]["far_hits"]
    if name=="2023_remaining":
        assert len(y)==191 and r["archive"]["positives"]==877
        groups,idx = np.unique(ids,return_inverse=True)
        n = len(groups)
        draws = np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
        boot = {k:resample(v,y,mask,idx.ravel(),draws) for k,v in maps.items()}
        for k in maps:
            np.testing.assert_allclose(boot[k][0],r[k]["ap"])
        np.savez(dest.with_suffix(".npz"),**boot)
    result = dict(audit=audit,windows=len(y),eligible=int(mask.sum()),pooled=r)
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(result,indent=2,allow_nan=False))
    temp.replace(dest)
    print(mode,group,name,condition,repeat,[round(v["ap"],7) for v in r.values()],flush=True)


def evaluate(mode,group):
    for name in (["cv"] if group=="cv" else CASES):
        if group=="cv":
            data = training()
        else:
            path,wind,year = CASES[name]
            n = 12 if name=="validation" else len(list(path.glob(f"{year}_fire_*.npz")))
            data = load(path,(year,),n,wind)
        score(mode,group,name,data,"clean",0)
        for repeat in range(3 if name=="2023_remaining" else 1):
            score(mode,group,name,data,"block",repeat)
        del data


if __name__=="__main__":
    for mode in PARENTS:
        for group,key in (("cv","fold_2"),("0","seed_44"),("1","seed_47")):
            deadline = time.monotonic()+2400
            while "--wait" in sys.argv and not (checkpoint(key,mode)/"complete.json").exists():
                if time.monotonic()>deadline:
                    raise TimeoutError((mode,key))
                time.sleep(5)
            evaluate(mode,group)
