"""H8 score registered predictions on the common interior of five views."""
import json
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.spatial_shift import DIRECTIONS, translate, BlurGraph
from .wsts_h8 import OUT, MODES, BandGraph, OOF, STANDARD, training, event_folds, prepare
from .wsts_h7_eval import CASES, stats, DEVICE, folder, SEEDS, NEW, predict, load, resample

ARMS = ("archive","standard",*MODES)
VIEWS = dict(clean=(0,0), **dict(zip(("down","up","right","left"),DIRECTIONS)))


def predict_view(data, job, direction, arms=ARMS, checkpoint=None, blurred=("blur","both")):
    x,y,ids = data
    z = torch.from_numpy(x)
    dy,dx = direction
    if dy or dx:
        z = translate(z,dy,dx)
    result = {k:np.zeros(y.shape,dtype=np.float64) for k in arms}
    models = [BandGraph().to(DEVICE),BlurGraph().to(DEVICE)]
    cv = job=="cv"
    splits = event_folds(ids) if cv else [slice(None)]
    for i,held in enumerate(splits):
        batches = DataLoader(TensorDataset(z[held],torch.from_numpy(y[held])),batch_size=8)
        seeds = [48] if cv else (SEEDS,NEW)[int(job)]
        for seed in seeds:
            key = f"fold_{i}" if cv else f"seed_{seed}"
            base = OOF/key if cv else folder("bands",seed)
            for arm in arms:
                root = base if arm=="archive" else STANDARD/key if arm=="standard" else OUT/key/arm
                if checkpoint and arm!="archive":
                    root = checkpoint(key,arm)
                model = models[int(arm in blurred)]
                model.load_state_dict(torch.load(root/"best.pt",map_location="cpu",weights_only=True))
                scores = predict(model,batches,DEVICE,torch.cuda.is_bf16_supported())
                result[arm][held] += scores
    for arm,a in result.items():
        a /= len(seeds)
        if dy or dx:
            result[arm] = translate(torch.from_numpy(a),-dy,-dx).numpy()
    return result


def evaluate(job,name,*,output=OUT,trial=None,parent=None,checkpoint=None,diagnostic=None):
    arms = ("archive",parent,trial) if trial else ARMS
    blurred = (trial,) if trial else ("blur","both")
    dest = output/"results"/job/f"{name}.json"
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
    full = prepare(data)[2]
    far = x[:,1]<1/16
    mask = full.copy()
    mask[:,[0,-1],:] = False
    mask[:,:,[0,-1]] = False
    out = dict(windows=len(y),eligible=int(mask.sum()))
    boot = {}
    if name=="2023_remaining":
        groups,idx = np.unique(ids,return_inverse=True)
        n = len(groups)
        draws = np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    for view,d in VIEWS.items():
        maps = predict_view(data,job,d,arms,checkpoint,blurred)
        if view=="clean":
            original = maps
            out["full"] = stats(maps,y,full,far)
            ref = json.loads((STANDARD/("cv.json" if cv else f"evaluation_{job}.json")).read_text())["pooled" if cv else name]
            for a,b in (("archive","archive"),("standard","best")):
                if a not in arms:
                    continue
                np.testing.assert_allclose(out["full"][a]["ap"],ref[b]["ap"],atol=1e-8)
                assert out["full"][a]["hits"]==ref[b]["hits"]
        r = stats(maps,y,mask,far)
        if diagnostic is not None:
            diagnostic(maps,y,mask,far,r)
        for k in arms:
            r[k]["mae"] = float(np.abs(maps[k][mask]-original[k][mask]).mean())
        if cv:
            folds = [stats({k:v[h] for k,v in maps.items()},y[h],mask[h],far[h]) for h in event_folds(ids)]
            for k in arms:
                r[k]["folds"] = [row[k]["ap"] for row in folds]
                r[k]["macro"] = float(np.mean(r[k]["folds"]))
        if name=="2023_remaining":
            boot[view] = {k:resample(v,y,mask,idx.ravel(),draws) for k,v in maps.items()}
            for k in arms:
                np.testing.assert_allclose(boot[view][k][0],r[k]["ap"])
        out[view] = r
        print(job,name,view,[round(r[k]["ap"],6) for k in arms],flush=True)
    out["shifted"] = {k:{m:float(np.mean([out[v][k][m] for v in VIEWS if v!="clean"]))
                          for m in out["clean"][k] if m!="folds"} for k in arms}
    if boot:
        boot["shifted"] = {k:np.mean([boot[v][k] for v in VIEWS if v!="clean"],axis=0) for k in arms}
        for v in ("clean","shifted"):
            for k in ((trial,) if trial else MODES):
                for ref in ("archive",parent or "standard"):
                    delta = boot[v][k]-boot[v][ref]
                    out[v][k]["ci_"+ref] = np.nanpercentile(delta[1:],[2.5,97.5]).tolist()
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(out,indent=2,allow_nan=False))
    temp.replace(dest)


if __name__=="__main__":
    for group in sys.argv[1:] or ("cv","0","1"):
        for cohort in (["cv"] if group=="cv" else CASES):
            evaluate(group,cohort)
