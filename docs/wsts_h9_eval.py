"""Compare selected H9 models, disabling the residual at the same checkpoint."""
import json
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from scipy.ndimage import binary_erosion
from .wsts_h9 import OUT, STANDARD, OOF, PointGraph, BandGraph, training, event_folds, prepare
from .wsts_h7_eval import CASES, stats, DEVICE, folder, SEEDS, NEW, predict, load, resample, top_one_percent

ARMS = ("archive","standard","disabled","point")


def evaluate(job,name):
    dest = OUT/"results"/job/f"{name}.json"
    if dest.exists():
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    cv = job=="cv"
    if cv:
        data = training()
    else:
        path,wind,year = CASES[name]
        n = 12 if name=="validation" else len(list(path.glob(f"{year}_fire_*.npz")))
        data = load(path,(year,),n,wind)
    x,y,ids = data
    mask = prepare(data)[2]
    far = x[:,1]<1/16
    scores = {k:np.zeros(y.shape,dtype=np.float64) for k in ARMS}
    base,point = BandGraph().to(DEVICE),PointGraph().to(DEVICE)
    out = dict(windows=len(y),eligible=int(mask.sum()))
    for i,h in enumerate(event_folds(ids) if cv else [slice(None)]):
        batches = DataLoader(TensorDataset(torch.from_numpy(x[h]),torch.from_numpy(y[h])),batch_size=8)
        seeds = [48] if cv else (SEEDS,NEW)[int(job)]
        for seed in seeds:
            key = f"fold_{i}" if cv else f"seed_{seed}"
            archive = OOF/key if cv else folder("bands",seed)
            for arm,root in (("archive",archive),("standard",STANDARD/key),("point",OUT/key/"point")):
                model = point if arm=="point" else base
                model.load_state_dict(torch.load(root/"best.pt",map_location="cpu",weights_only=True))
                for k in (("disabled","point") if arm=="point" else [arm]):
                    point.refine = k=="point"
                    scores[k][h] += predict(model,batches,DEVICE,torch.cuda.is_bf16_supported())
    for s in scores.values():
        s /= len(seeds)
    r = stats(scores,y,mask,far)
    ref = json.loads((STANDARD/("cv.json" if cv else f"evaluation_{job}.json")).read_text())["pooled" if cv else name]
    for a,b in (("archive","archive"),("standard","best")):
        np.testing.assert_allclose(r[a]["ap"],ref[b]["ap"],atol=1e-8)
        assert r[a]["hits"]==ref[b]["hits"]
    if cv:
        folds = [stats({k:v[h] for k,v in scores.items()},y[h],mask[h],far[h]) for h in event_folds(ids)]
        for k in ARMS:
            r[k]["folds"] = [row[k]["ap"] for row in folds]
            r[k]["macro"] = float(np.mean(r[k]["folds"]))
    if name=="2023_remaining":
        assert len(y)==191 and r["archive"]["positives"]==877
        groups,idx = np.unique(ids,return_inverse=True)
        n = len(groups)
        draws = np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
        boot = {k:resample(v,y,mask,idx.ravel(),draws) for k,v in scores.items()}
        for k in ARMS:
            np.testing.assert_allclose(boot[k][0],r[k]["ap"])
            if k!="point":
                out["ci_vs_"+k] = np.nanpercentile((boot["point"]-boot[k])[1:],[2.5,97.5]).tolist()
    # Boundary of tomorrow's fire in the original grid before eligibility filtering.
    fire = y==1
    edge = (fire & ~binary_erosion(fire,structure=np.ones((1,3,3),bool)))[mask]
    order = np.random.default_rng(42).permutation(len(edge))
    out["edge_positives"] = int(edge.sum())
    for k in ARMS:
        ix = top_one_percent(scores[k][mask],order)
        r[k]["edge_hits"] = int(edge[ix].sum())
        r[k]["false_alarms"] = r[k]["alerts"]-r[k]["hits"]
    out["pooled"] = r
    dest.write_text(json.dumps(out,indent=2,allow_nan=False))
    print(job,name,[round(r[k]["ap"],7) for k in ARMS],flush=True)


if __name__=="__main__":
    for group in sys.argv[1:] or ("cv","0","1"):
        for cohort in (["cv"] if group=="cv" else CASES):
            evaluate(group,cohort)
