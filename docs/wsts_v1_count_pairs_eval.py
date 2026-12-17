"""Compare each count model against its own architecture on identical windows."""
import json
import numpy as np
import torch
from .wsts_v1_count_pairs import OUT, CONTROL, BANDS, SEEDS, GraphUNet, BandGraph
from .wsts_v1_regularization_eval import (DEVICE, load, DATA, WIND, prepare,
    rank_metrics, average_precision, DATA_2016, DATA_2022, DATA_2023, NEW_2023, predict, resample)
from .final_benchmark import top_one_percent


def count_stats(predicted,y,mask):
    actual = ((y==1)&mask).sum((1,2))
    error = predicted-actual
    return dict(mae=float(np.abs(error).mean()),bias=float(error.mean()),
                log_mae=float(np.abs(np.log1p(predicted)-np.log1p(actual)).mean()),
                positives=int(actual.sum()))


def evaluate(name,folder,wind,year,training,*,models=None,extra_references=None):
    n = 12 if name=="validation" else len(list(folder.glob(f"{year}_fire_*.npz")))
    data = load(folder,(year,),n,wind)
    loader,y,mask = prepare(data)
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    groups,ids = np.unique(data[2],return_inverse=True)
    ng = len(groups)
    draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
    results,boots = {},{}
    trials = models is not None
    if not trials:
        models = (("v1",CONTROL/"dropout",GraphUNet),("bands",BANDS/"bands",BandGraph),
            ("v1_count",OUT/"v1_count",GraphUNet),("bands_count",OUT/"bands_count",BandGraph))
    for key,root,factory in models:
        model = factory().to(DEVICE)
        scores = np.zeros_like(y,dtype=np.float64)
        counts = np.zeros(len(y))
        single = []
        for seed in SEEDS:
            path = root/f"seed_{seed}"/"best.pt"
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            s = predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
            assert s.shape==y.shape and np.isfinite(s).all()
            single.append(average_precision(s[mask],y[mask]==1))
            scores += s
            # Invert the positive weight per seed before summing expected pixels.
            counts += ((s/(s+20*(1-s)))*mask).sum((1,2),dtype=np.float64)
        scores /= len(SEEDS)
        metrics = rank_metrics(scores,y,mask,order)
        metrics["counts"] = count_stats(counts/len(SEEDS),y,mask)
        metrics["false_alerts"] = len(top_one_percent(scores[mask],order))-metrics["top_1pct_hits"]
        metrics["all_new"] = average_precision(scores[y!=-1],y[y!=-1]==1)
        metrics["individual_ap"] = single
        results[key] = metrics
        if name=="validation":
            np.testing.assert_allclose(metrics["ap"],training[key]["validation"]["ap"],atol=1e-8)
        if key in ("v1","bands"):
            ref = json.loads((BANDS/"evaluation.json").read_text())[name]["control" if key=="v1" else "bands"]
            np.testing.assert_allclose(metrics["ap"],ref["ap"],atol=1e-8)
        if name=="2023_remaining":
            assert len(y)==191 and (y[mask]==1).sum()==877
            b = resample(scores,y,mask,ids,draws)
            np.testing.assert_allclose(b[0],metrics["ap"])
            boots[key] = b[1:]
    if trials:
        distance = data[0][:,1]
        results["distance"] = rank_metrics(distance,y,mask,order)
        if boots:
            boots["distance"] = resample(distance,y,mask,ids,draws)[1:]
    for key in boots:
        if key in ("v1","bands","distance"):
            continue
        bases = ("v1","bands","distance") if trials else dict.fromkeys(("v1",key.split("_")[0]))
        if extra_references and key in extra_references:
            bases = (*bases,*extra_references[key])
        for base in bases:
            delta = boots[key]-boots[base]
            results[key]["ci95_vs_"+base] = np.nanpercentile(delta,[2.5,97.5]).tolist()
            results[key]["undefined_vs_"+base] = int(np.isnan(delta).sum())
    print(name,{k:round(v["ap"],6) for k,v in results.items()},flush=True)
    return results


if __name__=="__main__":
    training = json.loads((OUT/"training.json").read_text())
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    results = {name:evaluate(name,*case,training) for name,case in cases.items()}
    (OUT/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))
