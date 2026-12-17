"""Train on the same 566 windows with optional out-of-crop graph sources."""
from pathlib import Path
import json
import numpy as np
from src.models.exterior_graph import exterior_edges, ExteriorGraph
from .wsts_fetch_hours import CACHE
from .wsts_temporal_pilot import load_windows
from .wsts_v1_regularization import (SEEDS,RECIPES,fit,combine,prepare,load,
    SOURCE_SETS,EXPANSION_SET,DATA,WIND)

OUT = Path("runs/wsts_exterior")


def windows(directory,years,n,wind=WIND):
    return load_windows(years,n,data_dir=directory,wind_dir=wind,hour_dir=CACHE,exterior=exterior_edges)


def train(output=OUT,edge_dropout=0.):
    parts = [windows(*spec) for spec in (*SOURCE_SETS,EXPANSION_SET)]
    data = tuple(np.concatenate(a) for a in zip(*parts))
    del parts
    validation = windows(DATA,(2018,),12)
    assert len(data[1])==566 and set(data[2]).isdisjoint(validation[2])
    train,val = prepare(data),prepare(validation)
    print("Windows with exterior sources",[(len(x),int(x[:,10].any((1,2)).sum())) for x,_,_ in (data,validation)],flush=True)
    rows = {}
    for seed in SEEDS:
        dest = output/f"seed_{seed}"
        marker = dest/"complete.json"
        if not marker.exists():
            row = fit(train,val,seed,RECIPES["dropout"],dest,factory=lambda:ExteriorGraph(edge_dropout))
            marker.write_text(json.dumps(row))
        rows[seed] = json.loads(marker.read_text())
    result = combine(rows,output,val)
    print(result,flush=True)
    (output/"training.json").write_text(json.dumps(dict(seeds=rows,validation=result,edge_dropout=edge_dropout),indent=2))


if __name__=="__main__":
    train()
