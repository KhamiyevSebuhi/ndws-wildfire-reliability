"""Compare matched seed groups and replay early stopping without touching extra 2022."""
import json
import numpy as np
import torch
from .wsts_graph_replication import OUT, ROOTS, NEW, FLIP, folder, early, GraphUNet, BandGraph
from .wsts_v1_regularization import choose, RECIPES
from .wsts_v1_regularization_eval import (DEVICE, load, DATA, WIND, prepare,
    rank_metrics, average_precision, DATA_2016, DATA_2022, DATA_2023, NEW_2023, predict, resample)

OLD = (42,43,44)
GROUPS = {"old":OLD,"new":NEW,"six":OLD+NEW}


def plan():
    result = {}
    for key in ROOTS:
        result[key] = {}
        for seed in GROUPS["six"]:
            root = folder(key,seed)
            curve = json.loads((root/"curve.json").read_text())
            default = choose(curve,RECIPES["dropout"].tolerance)["step"]
            result[key][seed] = dict(default=default,early=early(curve),curve=curve)
    return result


def assess(name,spec,records):
    directory,wind,year = spec
    n = 12 if name=="validation" else len(list(directory.glob(f"{year}_fire_*.npz")))
    data = load(directory,(year,),n,wind)
    loader,y,mask = prepare(data)
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    groups,ids = np.unique(data[2],return_inverse=True)
    ng = len(groups)
    draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
    results = {g:{} for g in GROUPS}
    boots = {g:{} for g in GROUPS}
    ref = json.loads((FLIP/"evaluation.json").read_text())[name]
    if name=="2023_remaining":
        assert len(y)==191 and (y[mask]==1).sum()==877
    for key in ROOTS:
        model = (GraphUNet if key=="v1" else BandGraph)().to(DEVICE)
        for policy in ("default","early"):
            label = key if policy=="default" else key+"_early"
            sums = {g:np.zeros_like(y,dtype=float) for g in ("old","new")}
            singles = []
            for seed,r in records[key].items():
                step = r[policy]
                path = folder(key,seed)/f"step_{step}.pt"
                if name=="validation":
                    scores = np.load(path.with_name(f"val_{step}.npy"))
                else:
                    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                    scores = predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
                assert scores.shape==y.shape and np.isfinite(scores).all()
                sums["old" if seed in OLD else "new"] += scores
                singles.append(average_precision(scores[mask],y[mask]==1))
            sums["six"] = sums["old"]+sums["new"]
            for group,seeds in GROUPS.items():
                s = sums[group]/len(seeds)
                metrics = rank_metrics(s,y,mask,order)
                metrics["all_new"] = average_precision(s[y!=-1],y[y!=-1]==1)
                metrics["individual"] = [singles[seed-42] for seed in seeds]
                if group=="old" and policy=="default":
                    baseline = ref["bands_flip" if key=="flip" else key]
                    np.testing.assert_allclose(metrics["ap"],baseline["ap"],atol=1e-8)
                results[group][label] = metrics
                if name=="2023_remaining" and group!="old":
                    b = resample(s,y,mask,ids,draws)
                    np.testing.assert_allclose(b[0],metrics["ap"])
                    boots[group][label] = b[1:]
    for g,rows in boots.items():
        for label,b in rows.items():
            for other in dict.fromkeys(("bands","v1",label.split("_")[0],"bands_early")):
                if label==other:
                    continue
                delta = b-rows[other]
                results[g][label]["ci_vs_"+other] = np.nanpercentile(delta,[2.5,97.5]).tolist()
                results[g][label]["undefined_vs_"+other] = int(np.isnan(delta).sum())
    print(name,{g:[round(m["ap"],6) for m in results[g].values()] for g in ("new","six")},flush=True)
    return results


def main():
    records = plan()
    (OUT/"plan.json").write_text(json.dumps(records,indent=2))
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    results = {}
    for name,spec in cases.items():
        results[name] = assess(name,spec,records)
        (OUT/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
