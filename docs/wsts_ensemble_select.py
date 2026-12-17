"""Fit four simple score mixtures only on pre-2020-evaluation development cohorts."""
import json
import numpy as np
from src.wsts_ensemble import candidates, blend
from .wsts_ensemble_cache import ROOT, MODELS, CASES, ap

YEARS = {2016:("2016",),2018:("validation",),2022:("2022",),
         2023:("2023_original","2023_remaining")}


def select(values):
    # Year x candidate AP. Never use the held year's AP in choosing its weight.
    best = int(np.argmax(values.mean(axis=0)))
    held = []
    for i,year in enumerate(YEARS):
        train = np.delete(values,i,axis=0)
        j = int(np.argmax(train.mean(axis=0)))
        held.append(dict(year=year,index=j,held_ap=float(values[i,j]),
                         first_candidate_ap=float(values[i,0]),regret=float(values[i,best]-values[i,j])))
    return dict(index=best,dev=float(values[:,best].mean()),held=held,
                crossfit=float(np.mean([r["held_ap"] for r in held])))


def main():
    assert set(CASES)=={n for ns in YEARS.values() for n in ns}
    assert (ROOT/"development_events.json").exists()
    grid = candidates()
    vals = {k:[] for k in grid}
    controls = []
    for year,cohorts in YEARS.items():
        per_year = {k:[] for k in grid}
        singles = []
        for name in cohorts:
            folder = ROOT/name
            with np.load(folder/"labels.npz") as d:
                mask = d["mask"]
                far,t = d["far"][mask],d["y"][mask]==1
                assert all(k.startswith(str(year)+"_") for k in d["ids"])
            for group in (0,1):
                maps = [np.load(folder/f"{group}_{k}.npy",mmap_mode="r")[mask] for k in MODELS]
                singles.append([ap(s,t) for s in maps])
                for k,options in grid.items():
                    per_year[k].append([ap(blend(maps[1:],far,w),t) for w in options])
                del maps
        controls.append(np.mean(singles,axis=0).tolist())
        for k in grid:
            vals[k].append(np.mean(per_year[k],axis=0).tolist())
        print(year,"finished",flush=True)
    report = dict(years=list(YEARS),models=MODELS,singles=controls,variants={})
    selected = {}
    for k,options in grid.items():
        row = select(np.array(vals[k]))
        selected[k] = options[row["index"]]
        row.update(candidates=options,values=vals[k])
        report["variants"][k] = row
        print(k,selected[k],row["dev"],row["crossfit"],flush=True)
    (ROOT/"development.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    path = ROOT/"weights.json"
    payload = json.dumps(selected,indent=2)
    if path.exists():
        assert path.read_text()==payload
    else:
        path.write_text(payload)


if __name__=="__main__":
    main()
