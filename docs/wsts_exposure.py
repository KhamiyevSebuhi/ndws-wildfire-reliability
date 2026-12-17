"""Fixed-band exposure comparison on nested training event sets."""
import json
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
import torch
from .wsts_band_regularization import (SOURCE, EXP, expanded_data, run, RECIPES,
    BandGraph, combine, divergence)
from .wsts_band_regularization_cv import event_folds, score, predict, DEVICE, prepare
from .wsts_hybrid_oof import OUT as OOF
from .wsts_v1_bands import OUT as BANDS, SEEDS
from .wsts_bands_798 import describe

OUT = Path("runs/wsts_exposure")


def budget(n):
    interval = round(240*n/798)
    return replace(RECIPES["dropout"],steps=4*interval,interval=interval)


def shared_splits(ids):
    core = ids[:566]
    assert set(core).isdisjoint(ids[566:]) and set(ids[:668]).isdisjoint(ids[668:])
    for held in event_folds(core):
        selected = np.isin(ids,core[held])
        assert selected.sum()==held.sum()
        yield held,[(np.arange(len(ids))<n)&~selected for n in (668,798)]


def main():
    exp = json.loads((EXP/"training.json").read_text())["variants"]
    data,_,val = expanded_data(exp)
    small = tuple(a[:668] for a in data)
    assert describe(small)==exp["plus_20"]["data"]
    assert sorted(set(small[2].tolist()))==json.loads((EXP/"plus_20"/"seed_42"/"completed.json").read_text())["info"]["events"]
    train = prepare(small)
    cfg = budget(668)
    rows = {s:run(train,val,cfg,s,OUT/"668"/f"seed_{s}") for s in SEEDS}
    report = {"566":json.loads((BANDS/"training.json").read_text())["variants"]["bands"],
              "668":dict(settings=asdict(cfg),seeds=rows,validation=combine(rows,OUT/"668",val)),
              "798":json.loads((SOURCE/"training.json").read_text())["bands_960"]}
    assert report["798"]["settings"]==asdict(budget(798))
    for k,v in report.items():
        v["warnings"] = [seed for seed,row in v["seeds"].items() if divergence(row)]
        print(k,v["validation"]["ap"],v["warnings"],flush=True)
    (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    del train
    with np.load(OOF/"oof.npz") as cached:
        y,mask,fold = cached["y"],cached["mask"],cached["fold"]
        assert np.array_equal(data[2][:566],cached["ids"]) and np.array_equal(y,data[1][:566])
        maps = {"566":cached["scores"],"668":np.full(y.shape,np.nan,np.float32),
                "798":np.full(y.shape,np.nan,np.float32)}
    results = {}
    for i,(held,subsets) in enumerate(shared_splits(data[2])):
        assert np.array_equal(held,fold==i)
        test = prepare(tuple(a[:566][held] for a in data))
        assert np.array_equal(test[2],mask[held])
        result = dict(events=sorted(set(data[2][:566][held].tolist())),windows=int(held.sum()))
        result["566"] = score(maps["566"][held],y[held],mask[held])
        for k,ix in zip(("668","798"),subsets):
            cfg = budget(int(ix.sum()))
            dest = OUT/"folds"/str(i)/k
            assert not set(result["events"]).intersection(data[2][ix])
            row = run(prepare(tuple(a[ix] for a in data)),val,cfg,48,dest)
            model = BandGraph().to(DEVICE)
            model.load_state_dict(torch.load(dest/"best.pt",map_location="cpu",weights_only=True))
            s = predict(model,test[0],DEVICE,torch.cuda.is_bf16_supported())
            maps[k][held] = s
            result[k] = dict(**score(s,y[held],mask[held]),ntrain=int(ix.sum()),steps=cfg.steps,
                             selected=row["selected"],stopped=row["stopped"],flag=divergence(row))
            print(i,k,result[k],flush=True)
        results[i] = result
    assert all(np.isfinite(m).all() for m in maps.values())
    results["pooled"] = {k:score(m,y,mask) for k,m in maps.items()}
    (OUT/"folds.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    print(results["pooled"],flush=True)


if __name__=="__main__":
    main()
