"""Match 566-window exposure, test regularization only on training/validation evidence."""
from dataclasses import asdict, replace
from pathlib import Path
import json
from .wsts_bands_798 import (OUT as BASE, EXP, expanded_data, SEEDS, RECIPES,
    GraphUNet, BandGraph, fit, combine, describe)

OUT = Path("runs/wsts_798_duration")
FACTORIES = {"v1":GraphUNet,"bands":BandGraph}


def divergence(row):
    early,last = row["curve"][-2:]
    return (last["train"]["ap"]>early["train"]["ap"] and last["val"]["ap"]<early["val"]["ap"]
            or last["train"]["loss"]<early["train"]["loss"] and last["val"]["loss"]>early["val"]["loss"])


def main():
    exp = json.loads((EXP/"training.json").read_text())["variants"]
    data,train,val = expanded_data(exp)
    recipe = replace(RECIPES["dropout"],steps=960,interval=240)
    controls = json.loads((BASE/"training.json").read_text())
    report = {k+"_798":controls[k+"_798"] for k in FACTORIES}
    for seed in SEEDS:
        saved = json.loads((EXP/"plus_40"/f"seed_{seed}"/"completed.json").read_text())
        assert saved["info"]["events"]==sorted(set(data[2]))
    queue = [(k,k+"_960",recipe) for k in FACTORIES]
    while queue:
        arch,key,cfg = queue.pop(0)
        folder = OUT/key
        rows = {}
        for seed in SEEDS:
            dest = folder/f"seed_{seed}"
            marker = dest/"complete.json"
            if marker.is_file():
                saved = json.loads(marker.read_text())
                assert saved["settings"]==asdict(cfg) and (dest/"best.pt").exists()
                rows[seed] = saved["row"]
            else:
                rows[seed] = fit(train,val,seed,cfg,dest,factory=FACTORIES[arch])
                marker.write_text(json.dumps(dict(settings=asdict(cfg),row=rows[seed]),allow_nan=False))
        result = combine(rows,folder,val)
        flags = [seed for seed,r in rows.items() if divergence(r)]
        report[key] = dict(settings=asdict(cfg),data=describe(data),seeds=rows,validation=result,flags=flags)
        print(key,result["ap"],"late divergence",flags,flush=True)
        if key.endswith("_960") and flags:
            queue.append((arch,key+"_drop25",replace(cfg,dropout=.25)))
        (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
