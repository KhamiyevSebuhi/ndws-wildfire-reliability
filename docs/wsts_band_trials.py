"""One matched three-seed graph hypothesis per invocation."""
import sys
import json
from dataclasses import asdict
from pathlib import Path
from .wsts_v1_regularization import SEEDS, RECIPES, datasets, fit, combine
from .wsts_v1_bands import OUT as BANDS
from src.models import band_trials

OUT = Path("runs/wsts_band_trials")
NAMES = dict(temporal="TemporalGraph",wind="WindGraph",learned="LearnedGraph",dynamic="DynamicGraph")


def train(key):
    factory = getattr(band_trials,NAMES[key])
    train,val = datasets()
    recipe = RECIPES["dropout"]
    base = json.loads((BANDS/"training.json").read_text())["variants"]["bands"]
    assert base["settings"]==asdict(recipe)
    folder = OUT/key
    rows = {}
    for seed in SEEDS:
        dest = folder/f"seed_{seed}"
        rows[seed] = fit(train,val,seed,recipe,dest,factory=factory)
    result = combine(rows,folder,val)
    report = dict(settings=asdict(recipe),seeds=rows,validation=result)
    print(key,result,flush=True)
    (folder/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    for key in sys.argv[1:]:
        train(key)
