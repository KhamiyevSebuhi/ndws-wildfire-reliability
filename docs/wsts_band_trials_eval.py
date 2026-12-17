"""Evaluate all single changes on the same development cohorts."""
import json
import torch
from .wsts_band_trials import OUT, BANDS, SEEDS, NAMES, band_trials
from .wsts_v1_count_pairs_eval import (evaluate, CONTROL, GraphUNet, BandGraph,
    DATA,WIND,NEW_2023,DATA_2023,DATA_2022,DATA_2016)


def main():
    t = json.loads((BANDS/"training.json").read_text())
    training = {"v1":t["control"],"bands":t["variants"]["bands"]}
    models = [("v1",CONTROL/"dropout",GraphUNet),("bands",BANDS/"bands",BandGraph)]
    for k,name in NAMES.items():
        training[k] = json.loads((OUT/k/"training.json").read_text())
        factory = getattr(band_trials,name)
        models.append((k,OUT/k,factory))
        for seed in SEEDS:
            model = factory()
            model.load_state_dict(torch.load(OUT/k/f"seed_{seed}"/"best.pt",map_location="cpu",weights_only=True))
            row = training[k]["seeds"][str(seed)]
            if k=="learned":
                row["cuts"] = model.cuts().detach().tolist()
            if k=="wind":
                row["strength"] = torch.nn.functional.softplus(model.strength).item()
    winner = max(training,key=lambda k:training[k]["validation"]["ap"])
    print("Validation choice",winner,flush=True)
    (OUT/"training.json").write_text(json.dumps(dict(winner=winner,models=training),indent=2,allow_nan=False))
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    results = {}
    for name,case in cases.items():
        results[name] = evaluate(name,*case,training,models=models)
        (OUT/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
