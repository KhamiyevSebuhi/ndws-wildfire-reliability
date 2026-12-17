"""Regularization ablations on 798 training windows, matched seed replication."""
import json
from pathlib import Path
from dataclasses import replace, asdict
from .wsts_798_duration import (OUT as SOURCE, EXP, expanded_data, RECIPES, BandGraph,
                                fit, combine, divergence)

OUT = Path("runs/wsts_band_regularization")
BASE = replace(RECIPES["dropout"],steps=960,interval=240,dropout=.25)
CONFIGS = {"control":BASE,"drop30":replace(BASE,dropout=.30),"decay":replace(BASE,decay=.01)}
GROUPS = {"original":(42,43,44),"replication":(45,46,47)}


def root(key,seed):
    if key=="control" and seed in GROUPS["original"]:
        return SOURCE/"bands_960_drop25"
    return OUT/key


def run(train,val,cfg,seed,dest):
    marker = dest/"complete.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        assert saved["settings"]==asdict(cfg) and (dest/"best.pt").is_file()
        return saved["row"]
    row = fit(train,val,seed,cfg,dest,factory=BandGraph)
    marker.write_text(json.dumps(dict(settings=asdict(cfg),row=row),allow_nan=False))
    return row


def main():
    exp = json.loads((EXP/"training.json").read_text())["variants"]
    data,train,val = expanded_data(exp)
    control = json.loads((SOURCE/"training.json").read_text())["bands_960_drop25"]
    assert describe_ids(data)==json.loads((EXP/"plus_40"/"seed_42"/"completed.json").read_text())["info"]["events"]
    OUT.mkdir(parents=True,exist_ok=True)
    results = {}
    for group,seeds in GROUPS.items():
        results[group] = {}
        for key,cfg in CONFIGS.items():
            folder = root(key,seeds[0])
            rows = {s:run(train,val,cfg,s,folder/f"seed_{s}") for s in seeds}
            metrics = combine(rows,folder,val)
            if key=="control" and group=="original":
                assert abs(metrics["ap"]-control["validation"]["ap"])<1e-8
            flags = [s for s in seeds if divergence(rows[s])]
            results[group][key] = dict(settings=asdict(cfg),seeds=rows,flags=flags,validation=metrics)
            print(group,key,metrics["ap"],flags,flush=True)
            (OUT/"training.json").write_text(json.dumps(results,indent=2,allow_nan=False))
        if group=="original":
            # Prefer fewer warnings, then higher validation AP. No external scores used.
            chosen = min(("drop30","decay"),key=lambda k:(len(results[group][k]["flags"]),
                                                           -results[group][k]["validation"]["ap"]))
            (OUT/"candidate.json").write_text(json.dumps(chosen))
            print("Candidate for paired event folds",chosen,flush=True)


def describe_ids(data):
    return sorted(set(data[2].tolist()))


if __name__=="__main__":
    main()
