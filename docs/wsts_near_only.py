"""Restrict distance correction to (5,15], preserving far scores exactly."""
from pathlib import Path
import json
import numpy as np
import torch
from .wsts_hybrid_eval import (DATA, WIND, DATA_2016, DATA_2022, DATA_2023, NEW_2023,
    BandGraph, load, prepare, DEVICE, predict, folder, metrics, average_precision, pack, resample)
from .wsts_hybrid_oof import OUT

GRID = (0.,.05,.10,.25,.5,1.)


def correct(s,p,alpha):
    # Reciprocal distance is 1/(1+d). Anchor the multiplier at d=10.
    adjusted = s.copy()
    near = (p>=1/16)&(p<1/6)
    adjusted[near] *= (11*p[near])**alpha
    return adjusted


def main():
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    ref = json.loads((OUT/"evaluation.json").read_text())
    model = BandGraph().to(DEVICE)
    results = {}
    for name,(directory,wind,year) in cases.items():
        n = 12 if name=="validation" else len(list(directory.glob(f"{year}_fire_*.npz")))
        data = load(directory,(year,),n,wind)
        loader,y,mask = prepare(data)
        order = np.random.default_rng(42).permutation(int(mask.sum()))
        groups,ids = np.unique(data[2],return_inverse=True)
        ng = len(groups)
        draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
        results[name] = {}
        for group,seeds in (("original",range(42,45)),("replication",range(45,48))):
            scores = np.zeros(y.shape,dtype=float)
            for seed in seeds:
                model.load_state_dict(torch.load(folder("bands",seed)/"best.pt",map_location="cpu",weights_only=True))
                scores += predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
            s,p,t = pack(scores/len(seeds),data[0][:,1],y,mask)
            if name=="validation" and group=="original":
                grid = {a:average_precision(correct(s,p,a),t) for a in GRID}
                alpha = max(grid,key=grid.get)
                results["grid"] = grid
                results["alpha"] = alpha
                print(grid,flush=True)
            base = ref[name][group]["bands"]
            np.testing.assert_allclose(average_precision(s,t),base["ap"],atol=1e-8)
            rows = {}
            for key,a in (("selected",alpha),("fixed",.25)):
                z = correct(s,p,a)
                assert np.array_equal(s[p<1/16],z[p<1/16])
                r = metrics(z,p,t,order)
                assert r["far_ap"]==base["far_ap"]
                if name=="2023_remaining":
                    full = np.zeros_like(scores)
                    full[mask] = z
                    diff = resample(full,y,mask,ids,draws)-resample(scores/len(seeds),y,mask,ids,draws)
                    np.testing.assert_allclose(diff[0],r["ap"]-base["ap"],atol=1e-10)
                    r["ci95"] = np.nanpercentile(diff[1:],[2.5,97.5]).tolist()
                rows[key] = r
            results[name][group] = rows
            print(name,group,rows["selected"]["ap"],rows["fixed"]["ap"],flush=True)
        (OUT/"near_only.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
