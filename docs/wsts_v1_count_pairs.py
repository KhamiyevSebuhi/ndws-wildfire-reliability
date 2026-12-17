"""Matched V1 and distance-band experiments with auxiliary far count loss."""
import json
from dataclasses import asdict
from pathlib import Path
from src.models.v1_ablation import count_loss
from src.models.band_graph import BandGraph
from .wsts_v1_regularization import (
    OUT as CONTROL, GraphUNet, SEEDS, RECIPES, datasets, fit, combine)
from .wsts_v1_bands import OUT as BANDS

OUT = Path("runs/wsts_v1_count_pairs")


def main():
    train,val = datasets()
    recipe = RECIPES["dropout"]
    controls = {"v1":json.loads((CONTROL/"recipes.json").read_text())["dropout"],
                "bands":json.loads((BANDS/"training.json").read_text())["variants"]["bands"]}
    assert all(v["settings"]==asdict(recipe) for v in controls.values())
    report = dict(controls)
    for name,factory in [("v1",GraphUNet),("bands",BandGraph)]:
        key = name+"_count"
        folder = OUT/key
        rows = {}
        for seed in SEEDS:
            dest = folder/f"seed_{seed}"
            rows[seed] = fit(train,val,seed,recipe,dest,factory=factory,auxiliary=count_loss)
        result = combine(rows,folder,val)
        report[key] = dict(settings=asdict(recipe),seeds=rows,validation=result,
                           auxiliary="0.01 smooth L1 on log1p far unseen counts")
        print(key,result,flush=True)
        (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    winner = max(report,key=lambda k:report[k]["validation"]["ap"])
    print("Validation choice",winner,flush=True)
    (OUT/"selection.json").write_text(json.dumps(dict(winner=winner)))


if __name__=="__main__":
    main()
