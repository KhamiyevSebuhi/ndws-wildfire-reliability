"""Factorial check of training-only horizontal reflection and band attention."""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
from .wsts_v1_augmentation import OUT as AUG, RATE, TrainViews
from .wsts_v1_regularization import SEEDS, RECIPES, datasets, fit, combine
from .wsts_v1_count_pairs_eval import (evaluate, CONTROL, BANDS, GraphUNet, BandGraph,
    DATA, WIND, NEW_2023, DATA_2023, DATA_2022, DATA_2016)

OUT = Path("runs/wsts_bands_reflection")


def train():
    train_data,val = datasets()
    assert len(train_data[0].dataset)==566
    a = json.loads((AUG/"training.json").read_text())
    b = json.loads((BANDS/"training.json").read_text())
    recipe = RECIPES["dropout"]
    assert RATE==a["rate"]==.25
    assert b["variants"]["bands"]["settings"]==b["control"]["settings"]==asdict(recipe)
    training = dict(v1=b["control"],bands=b["variants"]["bands"],v1_flip=a["variants"]["horizontal"])
    rows = {}
    for seed in SEEDS:
        views = TrainViews(train_data[0].dataset,seed)
        rows[seed] = fit(train_data,val,seed,recipe,OUT/f"seed_{seed}",
                         factory=BandGraph,training_dataset=views)
        rows[seed].update(draws=views.draws,reflected=views.used)
        ref = training["v1_flip"]["seeds"][str(seed)]
        assert views.draws==8*rows[seed]["stopped"]
        if views.draws==ref["draws"]:
            assert views.used==ref["requested"]
        print(seed,views.used,views.draws,flush=True)
    result = combine(rows,OUT,val)
    training["bands_flip"] = dict(settings=asdict(recipe),rate=RATE,seeds=rows,validation=result)
    print(result,flush=True)
    (OUT/"training.json").write_text(json.dumps(training,indent=2,allow_nan=False))


def compare():
    training = json.loads((OUT/"training.json").read_text())
    models = [("v1",CONTROL/"dropout",GraphUNet),("bands",BANDS/"bands",BandGraph),
              ("v1_flip",AUG/"horizontal",GraphUNet),("bands_flip",OUT,BandGraph)]
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    ref = json.loads((AUG/"evaluation.json").read_text())
    results = {}
    for name,case in cases.items():
        row = evaluate(name,*case,training,models=models,
                       extra_references={"bands_flip":("v1_flip",)})
        np.testing.assert_allclose(row["v1_flip"]["ap"],ref[name]["horizontal"]["ap"],atol=1e-8)
        results[name] = row
    (OUT/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    train()
    compare()
