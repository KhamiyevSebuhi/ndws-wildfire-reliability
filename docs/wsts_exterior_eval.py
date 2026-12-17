"""Fixed crop masks, strict full-raster sensitivity, and an inference ablation."""
import json
import numpy as np
import torch
from .wsts_exterior import OUT, SEEDS, windows, prepare, load, DATA, WIND, ExteriorGraph, load_windows, CACHE
from .wsts_v1_bands import OUT as BASE, BandGraph
from .wsts_v1_regularization_eval import (DEVICE, predict, rank_metrics, average_precision,
    DATA_2016, DATA_2022, DATA_2023, NEW_2023, resample)
from .final_benchmark import top_one_percent


def assess(name,folder,wind,year,output=OUT):
    n = 12 if name=="validation" else len(list(folder.glob(f"{year}_fire_*.npz")))
    data = windows(folder,(year,),n,wind)
    x,y,events = data
    ref = load(folder,(year,),n,wind)
    assert np.array_equal(x[:,:10],ref[0]) and np.array_equal(y,ref[1]) and np.array_equal(events,ref[2])
    loader,_,mask = prepare(data)
    base_loader,_,m = prepare(ref)
    assert np.array_equal(m,mask)
    full = load_windows((year,),n,data_dir=folder,wind_dir=wind,hour_dir=CACHE,full_distance=True)
    assert np.array_equal(y,full[1]) and np.array_equal(events,full[2])
    p = full[0][:,1].copy()
    del full
    closer = mask & (p>x[:,1])
    strict = mask & (p<np.float32(1/6))
    far = x[:,1]<np.float32(1/16)
    pos = (y==1)&mask
    active = x[:,10].any((1,2))
    assert not closer[~active].any()
    details = dict(windows=len(y),with_outside=int(active.sum()),positives=int(pos.sum()),
        closer_pixels=int(closer.sum()),closer_pos=int((pos&closer).sum()),
        excluded_pos=int((pos&~strict).sum()),far_pos=int((pos&far).sum()),
        far_closer_pos=int((pos&far&closer).sum()))
    print(name,details,flush=True)
    if name=="2023_remaining":
        assert details["closer_pixels"]==103143 and details["closer_pos"]==52
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    ng,ids = np.unique(events,return_inverse=True)
    n = len(ng)
    draws = np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    boots,results = {},{}
    for key in ("bands","exterior","off"):
        if key=="off":
            x[:,10] = 0
        original = key=="bands"
        root = BASE/"bands" if original else output
        model = (BandGraph if original else ExteriorGraph)().to(DEVICE)
        score = np.zeros_like(y,dtype=float)
        single = []
        for seed in SEEDS:
            path = root/f"seed_{seed}"/"best.pt"
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            s = predict(model,base_loader if original else loader,DEVICE,torch.cuda.is_bf16_supported())
            assert np.isfinite(s).all()
            single.append(average_precision(s[mask],pos[mask]))
            score += s
        score /= len(SEEDS)
        if key=="exterior":
            enabled = score
        if key=="off":
            np.testing.assert_allclose(enabled[~active],score[~active],atol=1e-7)
        r = rank_metrics(score,y,mask,order)
        r["strict"] = average_precision(score[strict],pos[strict])
        r["all_new"] = average_precision(score[y!=-1],y[y!=-1]==1)
        r["individual"] = single
        r["closer_ap"] = average_precision(score[closer],pos[closer]) if (pos&closer).any() else None
        top = top_one_percent(score[mask],order)
        r["closer_hits"] = int((pos&closer)[mask][top].sum())
        r["far_hits"] = int((pos&far)[mask][top].sum())
        r["far_ap"] = average_precision(score[mask&far],pos[mask&far])
        if original:
            baseline = json.loads((BASE/"evaluation.json").read_text())[name]["bands"]
            np.testing.assert_allclose(r["ap"],baseline["ap"],atol=1e-8)
        if name=="validation" and key=="exterior":
            np.testing.assert_allclose(r["ap"],json.loads((output/"training.json").read_text())["validation"]["ap"],atol=1e-8)
        if name=="2023_remaining":
            b = resample(score,y,mask,ids,draws)
            np.testing.assert_allclose(b[0],r["ap"])
            boots[key] = b[1:]
        results[key] = r
    if boots:
        for k in ("bands","off"):
            diff = boots["exterior"]-boots[k]
            results["exterior"]["ci_vs_"+k] = np.nanpercentile(diff,[2.5,97.5]).tolist()
    print(name,{k:round(r["ap"],6) for k,r in results.items()},flush=True)
    return dict(details=details,models=results)


def compare(output=OUT):
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    results = {}
    for name,spec in cases.items():
        results[name] = assess(name,*spec,output=output)
        (output/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    compare()
