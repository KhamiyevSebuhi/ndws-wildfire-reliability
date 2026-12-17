"""Matched 2x2 comparison of extra events and distance-band attention."""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
from .wsts_v1_expansion import OUT as EXP, STAGES, SOURCE_SETS, EXPANSION_SET
from .wsts_v1_regularization import SEEDS, RECIPES, fit, combine, prepare, describe
from .wsts_v1_count_pairs_eval import (evaluate, CONTROL, BANDS, GraphUNet, BandGraph,
    load, DATA, WIND, NEW_2023, DATA_2023, DATA_2022, DATA_2016)

OUT = Path("runs/wsts_bands_798")


def expanded_data(exp):
    parts = [load(*spec) for spec in (*SOURCE_SETS,EXPANSION_SET)]
    assert sum(len(p[1]) for p in parts)==566
    for stage,key in zip(STAGES,("plus_20","plus_40"),strict=True):
        assert sorted(p.stem for p in stage.glob("*_fire_*.npz"))==exp[key]["added"]
        parts.append(load(stage,(2019,2021),20,stage))
    data = tuple(np.concatenate(a) for a in zip(*parts))
    validation = load(DATA,(2018,),12,WIND)
    assert describe(data)==exp["plus_40"]["data"] and len(data[1])==798
    assert len(set(data[2]))==sum(len(set(p[2])) for p in parts)
    assert set(data[2]).isdisjoint(validation[2])
    print(describe(data),flush=True)
    train_data,val = prepare(data),prepare(validation)
    return data,train_data,val


def train():
    exp = json.loads((EXP/"training.json").read_text())["variants"]
    b = json.loads((BANDS/"training.json").read_text())
    training = dict(v1=b["control"],bands=b["variants"]["bands"],v1_798=exp["plus_40"])
    recipe = RECIPES["dropout"]
    assert all(m["settings"]==asdict(recipe) for m in training.values())
    data,train_data,val = expanded_data(exp)
    rows = {}
    for seed in SEEDS:
        saved = json.loads((EXP/"plus_40"/f"seed_{seed}"/"completed.json").read_text())
        assert saved["info"]["events"]==sorted(set(data[2]))
        rows[seed] = fit(train_data,val,seed,recipe,OUT/f"seed_{seed}",factory=BandGraph)
    result = combine(rows,OUT,val)
    training["bands_798"] = dict(settings=asdict(recipe),data=describe(data),seeds=rows,validation=result)
    print(result,flush=True)
    (OUT/"training.json").write_text(json.dumps(training,indent=2,allow_nan=False))


def compare():
    training = json.loads((OUT/"training.json").read_text())
    models = [("v1",CONTROL/"dropout",GraphUNet),("bands",BANDS/"bands",BandGraph),
              ("v1_798",EXP/"plus_40",GraphUNet),("bands_798",OUT,BandGraph)]
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    ref = json.loads((EXP/"evaluation.json").read_text())
    results = {}
    for name,case in cases.items():
        row = evaluate(name,*case,training,models=models,
                       extra_references={"bands_798":("v1_798",)})
        np.testing.assert_allclose(row["v1_798"]["ap"],ref[name]["plus_40"]["ap"],atol=1e-8)
        results[name] = row
    (OUT/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    train()
    compare()
