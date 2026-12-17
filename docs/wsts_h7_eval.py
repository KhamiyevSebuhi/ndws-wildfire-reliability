"""H7 matched clean and corrupted inference. The scoring mask always comes from clean inputs."""
import json
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from src.missing_observations import MODES,censor
from src.evaluate_spread import top_one_percent
from .wsts_h7 import OUT,STANDARD,OOF,training,event_folds,BandGraph
from .wsts_h2_eval import (DEVICE,prepare,load,DATA,WIND,NEW_2023,DATA_2023,DATA_2022,
    DATA_2016,SEEDS,NEW,predict,resample,folder,average_precision)

ARMS = ("archive","standard",*MODES)
CASES = {"2023_remaining":(NEW_2023,NEW_2023,2023),"validation":(DATA,WIND,2018),
         "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
         "2016":(DATA_2016,DATA_2016,2016)}


def view(x,mode,seed):
    if mode=="clean":
        return x,dict(changed=0,empty=0)
    rng = np.random.default_rng(seed)
    z = np.stack([censor(a,mode,rng) for a in x])
    ix = slice(2,6) if mode=="temporal" else slice(0,1)
    changed = (x[:,ix]!=z[:,ix]).any((1,2,3))
    return z,dict(changed=int(changed.sum()),empty=int((~z[:,0].astype(bool).any((1,2))).sum()),
                  removed=int(x[:,ix].sum()-z[:,ix].sum()),sources=int(x[:,ix].sum()))


def ap(s,t):
    # Tied-score step AP only needs the ranks at positive thresholds.
    thresholds,freq = np.unique(-s[t],return_counts=True)
    ranks = np.searchsorted(np.sort(-s),thresholds,side="right")
    return float((freq*np.cumsum(freq)/ranks).sum()/freq.sum())


def stats(scores,y,mask,far):
    t = y[mask]==1
    order = np.random.default_rng(42).permutation(len(t))
    over = far[mask]
    result = {}
    for k,v in scores.items():
        s = v[mask]
        assert np.isfinite(s).all()
        ix = top_one_percent(s,order)
        result[k] = dict(ap=ap(s,t),hits=int(t[ix].sum()),alerts=len(ix),
                         far_hits=int((t[ix]&over[ix]).sum()),far_alerts=int(over[ix].sum()),
                         far_ap=ap(s[over],t[over]),positives=int(t.sum()))
    return result


def infer(model,loader,key,archive,arm):
    root = archive if arm=="archive" else STANDARD/key if arm=="standard" else OUT/key/arm
    model.load_state_dict(torch.load(root/"best.pt",map_location="cpu",weights_only=True))
    return predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())


def run(job,name,mode,repeat=0,data=None):
    is_cv = job=="cv"
    target = OUT/"results"/job/f"{name}_{mode}_{repeat}.json"
    if target.exists():
        return
    target.parent.mkdir(exist_ok=True,parents=True)
    if data is None and is_cv:
        data = training()
    elif data is None:
        path,wind,year = CASES[name]
        n = 12 if name=="validation" else len(list(path.glob(f"{year}_fire_*.npz")))
        data = load(path,(year,),n,wind)
    x,y,ids = data
    mask = prepare(data)[2]
    far = x[:,1]<1/16
    z,audit = view(x,mode,700001+repeat*100+list(["cv",*CASES]).index(name))
    model = BandGraph().to(DEVICE)
    out = {"audit":audit,"windows":len(y)}
    if is_cv:
        scores = {k:np.full(y.shape,np.nan,np.float32) for k in ARMS}
        with np.load(OOF/"oof.npz") as cache:
            np.testing.assert_array_equal(cache["ids"],ids)
            np.testing.assert_array_equal(cache["mask"],mask)
            np.testing.assert_array_equal(cache["y"],y)
            fold = cache["fold"]
        for i,held in enumerate(event_folds(ids)):
            assert np.array_equal(held,fold==i)
            key = f"fold_{i}"
            loader = DataLoader(TensorDataset(torch.from_numpy(z[held]),torch.from_numpy(y[held])),batch_size=8)
            for k in ARMS:
                scores[k][held] = infer(model,loader,key,OOF/key,k)
            out[str(i)] = stats({k:v[held] for k,v in scores.items()},y[held],mask[held],far[held])
        out["mean"] = {k:float(np.mean([out[str(i)][k]["ap"] for i in range(3)])) for k in ARMS}
        groups,g = np.unique(ids,return_inverse=True)
        ev = np.repeat(g.ravel(),mask.sum((1,2)))
        t = y[mask]==1
        keep = ev!=np.bincount(ev[t]).argmax()
        out["drop"] = {k:ap(v[mask][keep],t[keep]) for k,v in scores.items()}
    else:
        scores = {k:np.zeros(y.shape) for k in ARMS}
        seeds = (SEEDS,NEW)[int(job)]
        loader = DataLoader(TensorDataset(torch.from_numpy(z),torch.from_numpy(y)),batch_size=8)
        for seed in seeds:
            for k in ARMS:
                scores[k] += infer(model,loader,f"seed_{seed}",folder("bands",seed),k)
        for v in scores.values():
            v /= len(seeds)
    r = stats(scores,y,mask,far)
    if mode=="clean":
        ref = json.loads((STANDARD/("cv.json" if is_cv else f"evaluation_{job}.json")).read_text())["pooled" if is_cv else name]
        for k,old in (("standard","best"),("archive","archive")):
            np.testing.assert_allclose(r[k]["ap"],ref[old]["ap"],atol=1e-8)
            assert r[k]["hits"]==ref[old]["hits"]
    if name=="2023_remaining" and repeat==0:
        assert len(y)==191 and r["archive"]["positives"]==877
        groups,idx = np.unique(ids,return_inverse=True)
        n = len(groups)
        draws = np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
        boot = {k:resample(s,y,mask,idx,draws) for k,s in scores.items()}
        for k in MODES:
            np.testing.assert_allclose(boot[k][0],r[k]["ap"])
            for ref in ("archive","standard"):
                r[k]["ci_"+ref] = np.nanpercentile((boot[k]-boot[ref])[1:],[2.5,97.5]).tolist()
    out["pooled"] = r
    target.write_text(json.dumps(out,indent=2,allow_nan=False))
    print(job,name,mode,repeat,[round(r[k]["ap"],6) for k in ARMS],flush=True)


if __name__=="__main__":
    for job in sys.argv[1:] or ["cv","0","1"]:
        for name in (["cv"] if job=="cv" else CASES):
            if job=="cv":
                data = training()
            else:
                path,wind,year = CASES[name]
                n = 12 if name=="validation" else len(list(path.glob(f"{year}_fire_*.npz")))
                data = load(path,(year,),n,wind)
            for mode in ("clean",*MODES):
                run(job,name,mode,data=data)
            del data
