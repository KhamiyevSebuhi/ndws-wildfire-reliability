"""Re-score 566 and 798 controls, then paired 960-step variants."""
import json
import shutil
import numpy as np
from .wsts_v1_regularization import SEEDS, combine, prepare, load
from .wsts_798_duration import OUT, BASE, EXP, FACTORIES
from .wsts_bands_798 import CONTROL, BANDS, DATA, WIND, DATA_2022, DATA_2016, NEW_2023, DATA_2023, evaluate


def main():
    baseline = json.loads((BASE/"evaluation.json").read_text())
    training = json.loads((BASE/"training.json").read_text())
    training.update(json.loads((OUT/"training.json").read_text()))
    roots = dict(v1=CONTROL/"dropout",bands=BANDS/"bands",v1_798=EXP/"plus_40",bands_798=BASE)
    # Compare to the exact terminal step as well as validation-selected controls.
    val = prepare(load(DATA,(2018,),12,WIND))
    for arch in FACTORIES:
        control = arch+"_798"
        key = arch+"_end680"
        rows = {}
        for seed in SEEDS:
            src = roots[control]/f"seed_{seed}"
            dest = OUT/key/f"seed_{seed}"
            dest.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src/"step_680.pt",dest/"best.pt")
            rows[seed] = dict(training[control]["seeds"][str(seed)],selected=680)
        training[key] = dict(validation=combine(rows,roots[control],val))
    models,refs = [],{}
    for k in training:
        arch = k.split("_")[0]
        models.append((k,roots.get(k,OUT/k),FACTORIES[arch]))
        if "_960" in k:
            refs[k] = [arch+"_798",arch+"_end680"]
            if k.endswith("drop25"):
                refs[k].append(arch+"_960")
    assert all(arch+"_960" in training for arch in FACTORIES)
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    results = {}
    for name,case in cases.items():
        row = evaluate(name,*case,training,models=models,extra_references=refs)
        for k in roots:
            np.testing.assert_allclose(row[k]["ap"],baseline[name][k]["ap"],atol=1e-8)
        results[name] = row
        (OUT/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
