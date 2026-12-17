"""Nested extra events with the same V1 validation and stopping protocol."""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
from .wsts_v1_fetch_expansion import STAGES
from .wsts_v1_regularization import (OUT as CONTROL, SEEDS, RECIPES, fit, combine, prepare,
    describe, load, DATA, WIND, SOURCE_SETS, EXPANSION_SET)
from .wsts_v1_augmentation_eval import evaluate_all

OUT = Path("runs/wsts_v1_expansion")


def main():
    control = json.loads((CONTROL/"recipes.json").read_text())["dropout"]
    recipe = RECIPES["dropout"]
    assert control["settings"] == asdict(recipe)
    parts = [load(*spec) for spec in (*SOURCE_SETS,EXPANSION_SET)]
    validation = load(DATA,(2018,),12,WIND)
    val = prepare(validation)
    report = dict(control=control,variants={})
    assert sum(len(p[1]) for p in parts)==566
    for i,stage in enumerate(STAGES,1):
        paths = sorted(stage.glob("*_fire_*.npz"))
        if len(paths)!=20 or any(sum(p.name.startswith(str(y)) for p in paths)!=10 for y in (2019,2021)):
            raise RuntimeError(f"{stage} incomplete. Finish docs.wsts_v1_fetch_expansion and rerun to resume.")
        extra = load(stage,(2019,2021),20,stage)
        parts.append(extra)
        data = tuple(np.concatenate(a) for a in zip(*parts))
        assert len(set(data[2]))==sum(len(set(p[2])) for p in parts)
        assert set(data[2]).isdisjoint(validation[2])
        key = f"plus_{20*i}"
        folder = OUT/key
        print(key,describe(data),flush=True)
        train = prepare(data)
        rows = {}
        for seed in SEEDS:
            dest = folder/f"seed_{seed}"
            marker = dest/"completed.json"
            info = dict(events=sorted(set(data[2].tolist())),recipe=asdict(recipe),seed=seed)
            if marker.exists():
                saved = json.loads(marker.read_text())
                assert saved["info"]==info and (dest/"best.pt").exists()
                rows[seed] = saved["run"]
            else:
                rows[seed] = fit(train,val,seed,recipe,dest)
                marker.write_text(json.dumps(dict(info=info,run=rows[seed]),allow_nan=False))
        result = combine(rows,folder,val)
        report["variants"][key] = dict(settings=asdict(recipe),data=describe(data),
            added=[p.stem for p in paths],seeds=rows,validation=result)
        print(key,result,flush=True)
        candidates = {"control":control,**report["variants"]}
        report["winner"] = max(candidates,key=lambda k:candidates[k]["validation"]["ap"])
        (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    evaluate_all(OUT)


if __name__=="__main__":
    main()
