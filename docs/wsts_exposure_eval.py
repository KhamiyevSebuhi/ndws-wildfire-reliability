"""Evaluate selected and terminal checkpoints at matched training exposure."""
import json
import numpy as np
import torch
from .wsts_exposure import OUT, BANDS, SOURCE, SEEDS, DEVICE, BandGraph, predict, prepare
from .wsts_v1_regularization_eval import (load,DATA,WIND,NEW_2023,DATA_2023,DATA_2022,
    DATA_2016,resample,average_precision)
from .wsts_hybrid_eval import metrics
from .wsts_v1_count_pairs_eval import count_stats

ROOTS = {"566":BANDS/"bands","668":OUT/"668","798":SOURCE/"bands_960"}


def assess(name,folder,wind,year,training,roots=ROOTS,refs=("566","798")):
    n = 12 if name=="validation" else len(list(folder.glob(f"{year}_fire_*.npz")))
    data = load(folder,(year,),n,wind)
    loader,y,mask = prepare(data)
    truth = y[mask]==1
    proximity = data[0][:,1][mask]
    order = np.random.default_rng(42).permutation(len(truth))
    groups,ids = np.unique(data[2],return_inverse=True)
    ng = len(groups)
    draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
    model = BandGraph().to(DEVICE)
    results,boots = {},{}
    for key,root in roots.items():
        seeds = training[key]["seeds"]
        steps = training[key]["settings"]["steps"]
        assert all(r["stopped"]==steps for r in seeds.values())
        for end in (False,True):
            label = key+"_end" if end else key
            if end and all(r["selected"]==steps for r in seeds.values()):
                results[label] = results[key].copy()
                if key in boots:
                    boots[label] = boots[key]
                continue
            total = np.zeros_like(y,dtype=float)
            counts = np.zeros(len(y))
            individual = []
            for seed in SEEDS:
                path = root/f"seed_{seed}"/(f"step_{steps}.pt" if end else "best.pt")
                model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                s = predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
                assert s.shape==y.shape and np.isfinite(s).all()
                total += s
                counts += ((s/(s+20*(1-s)))*mask).sum((1,2),dtype=np.float64)
                individual.append(average_precision(s[mask],truth))
            total /= len(SEEDS)
            r = metrics(total[mask],proximity,truth,order)
            r["counts"] = count_stats(counts/len(SEEDS),y,mask)
            r["individual"] = individual
            r["all_new"] = average_precision(total[y!=-1],y[y!=-1]==1)
            if not end and name=="validation":
                np.testing.assert_allclose(r["ap"],training[key]["validation"]["ap"],atol=1e-8)
            if not end and key in ("566","798"):
                ref = json.loads((SOURCE/"evaluation.json").read_text())[name]
                np.testing.assert_allclose(r["ap"],ref["bands" if key=="566" else "bands_960"]["ap"],atol=1e-8)
            results[label] = r
            if name=="2023_remaining":
                assert len(y)==191 and int(truth.sum())==877
                b = resample(total,y,mask,ids,draws)
                np.testing.assert_allclose(b[0],r["ap"])
                boots[label] = b[1:]
    for k,b in boots.items():
        for ref in refs:
            if k in (ref,ref+"_end"):
                continue
            diff = b-boots[ref]
            results[k]["ci_vs_"+ref] = np.nanpercentile(diff,[2.5,97.5]).tolist()
            results[k]["undefined_vs_"+ref] = int(np.isnan(diff).sum())
    print(name,{k:round(v["ap"],6) for k,v in results.items()},flush=True)
    return results


def evaluate(out=OUT,roots=ROOTS,refs=("566","798"),baseline=None):
    training = json.loads((out/"training.json").read_text())
    if baseline is not None:
        training["566"] = baseline
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    results = {}
    for name,spec in cases.items():
        results[name] = assess(name,*spec,training,roots,refs)
        (out/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))

if __name__=="__main__":
    evaluate()
