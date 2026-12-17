"""Selected H10 checkpoints and common controls on unmodified data."""
import json
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from scipy.ndimage import binary_erosion
from .wsts_h10 import OUT, STANDARD, OOF, MODES, BandGraph, training, event_folds, prepare
from .wsts_h7_eval import CASES, stats, DEVICE, folder, SEEDS, NEW, predict, load, resample, top_one_percent

ARMS = ("archive","standard",*MODES)


def evaluate(job,name,*,output=OUT,modes=MODES,checkpoint=None,reference=None,extra_controls=()):
    arms = ("archive","standard",*modes)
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
    mask = prepare(data)[2]
    far = x[:,1]<1/16
    scores = {k:np.zeros(y.shape,dtype=np.float64) for k in arms}
    alt = {k:np.zeros_like(scores[k]) for k in arms[1:]}
    model = BandGraph().to(DEVICE)
    out = dict(windows=len(y),eligible=int(mask.sum()))
    for i,h in enumerate(event_folds(ids) if cv else [slice(None)]):
        batches = DataLoader(TensorDataset(torch.from_numpy(x[h]),torch.from_numpy(y[h])),batch_size=8)
        seeds = [48] if cv else (SEEDS,NEW)[int(job)]
        for seed in seeds:
            key = f"fold_{i}" if cv else f"seed_{seed}"
            archive = OOF/key if cv else folder("bands",seed)
            roots = {"archive":archive,"standard":STANDARD/key,**{m:(checkpoint(key,m) if checkpoint else OUT/key/m) for m in modes}}
            for k,root in roots.items():
                model.load_state_dict(torch.load(root/"best.pt",map_location="cpu",weights_only=True))
                preds = predict(model,batches,DEVICE,torch.cuda.is_bf16_supported())
                scores[k][h] += preds
                if k!="archive":
                    row = json.loads((root/"complete.json").read_text())
                    step = max(row["curve"],key=lambda v:v["val"]["ap"])["step"]
                    if step!=row["selected"]:
                        state = torch.load(root/f"step_{step}.pt",map_location="cpu",weights_only=True)
                        model.load_state_dict(state)
                        preds = predict(model,batches,DEVICE,torch.cuda.is_bf16_supported())
                    alt[k][h] += preds
    for s in (*scores.values(),*alt.values()):
        s /= len(seeds)
    out["ap_only"] = stats(alt,y,mask,far)
    r = stats(scores,y,mask,far)
    ref = json.loads((STANDARD/("cv.json" if cv else f"evaluation_{job}.json")).read_text())["pooled" if cv else name]
    for a,b in (("archive","archive"),("standard","best")):
        np.testing.assert_allclose(r[a]["ap"],ref[b]["ap"],atol=1e-8)
        assert r[a]["hits"]==ref[b]["hits"]
    if cv:
        folds = [stats({k:v[h] for k,v in scores.items()},y[h],mask[h],far[h]) for h in event_folds(ids)]
        for k in arms:
            r[k]["folds"] = [row[k]["ap"] for row in folds]
            r[k]["macro"] = float(np.mean(r[k]["folds"]))
        alt_folds = [stats({k:v[h] for k,v in alt.items()},y[h],mask[h],far[h]) for h in event_folds(ids)]
        for k in alt:
            out["ap_only"][k]["macro"] = float(np.mean([row[k]["ap"] for row in alt_folds]))
    if name=="2023_remaining":
        assert len(y)==191 and r["archive"]["positives"]==877
        groups,idx = np.unique(ids,return_inverse=True)
        n = len(groups)
        draws = np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
        boot = {k:resample(v,y,mask,idx.ravel(),draws) for k,v in scores.items()}
        for k in arms:
            np.testing.assert_allclose(boot[k][0],r[k]["ap"])
            if k in modes:
                for control in ("archive","standard") + ((reference,) if reference else ()) + extra_controls:
                    delta = boot[k]-boot[control]
                    r[k]["ci_"+control] = np.nanpercentile(delta[1:],[2.5,97.5]).tolist()
    # Boundary of tomorrow's fire in the original grid before eligibility filtering.
    fire = y==1
    edge = (fire & ~binary_erosion(fire,structure=np.ones((1,3,3),bool)))[mask]
    order = np.random.default_rng(42).permutation(len(edge))
    out["edge_positives"] = int(edge.sum())
    for k in arms:
        ix = top_one_percent(scores[k][mask],order)
        r[k]["edge_hits"] = int(edge[ix].sum())
        r[k]["false_alarms"] = r[k]["alerts"]-r[k]["hits"]
    if reference:
        old = json.loads((OUT/"results"/job/f"{name}.json").read_text())
        for block,current in (("pooled",r),("ap_only",out["ap_only"])):
            np.testing.assert_allclose(current[reference]["ap"],old[block]["hybrid"]["ap"],atol=1e-8)
            assert current[reference]["hits"]==old[block]["hybrid"]["hits"]
        distant = far[mask]
        candidates = order[distant[order]]
        budget = r["archive"]["far_alerts"]
        truth = y[mask]==1
        for k in arms:
            chosen = candidates[np.argsort(-scores[k][mask][candidates],kind="stable")[:budget]]
            r[k]["fixed_far_hits"] = int(truth[chosen].sum())
        assert r["archive"]["fixed_far_hits"]==r["archive"]["far_hits"]
    out["pooled"] = r
    dest.write_text(json.dumps(out,indent=2,allow_nan=False))
    print(job,name,[round(r[k]["ap"],7) for k in arms],flush=True)


if __name__=="__main__":
    for group in sys.argv[1:] or ("cv","0","1"):
        for cohort in (["cv"] if group=="cv" else CASES):
            evaluate(group,cohort)
