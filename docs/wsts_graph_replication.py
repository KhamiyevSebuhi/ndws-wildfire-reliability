"""Paired seed replication plus a prospective validation AP stopping rule."""
import json
from pathlib import Path
from .wsts_bands_reflection import (OUT as FLIP, BANDS, CONTROL, GraphUNet, BandGraph,
    datasets, RECIPES, TrainViews, fit)

OUT = Path("runs/wsts_graph_replication")
ROOTS = {"bands": BANDS/"bands", "flip": FLIP, "v1": CONTROL/"dropout"}
NEW = (45,46,47)


def early(curve):
    """After 340 updates, restore the last improving checkpoint at first AP decline."""
    eligible = [r for r in curve if r["step"]>=340]
    best = eligible[0]
    for row in eligible[1:]:
        if row["val"]["ap"]<=best["val"]["ap"]:
            break
        best = row
    return best["step"]


def folder(key,seed):
    return (ROOTS[key] if seed<45 else OUT/key)/f"seed_{seed}"


def main():
    train,val = datasets()
    assert len(train[0].dataset)==566
    for seed in NEW:
        for key in ROOTS:
            dest = folder(key,seed)
            marker = dest/"replication.json"
            if marker.exists() and (dest/"best.pt").exists():
                continue
            views = TrainViews(train[0].dataset,seed) if key=="flip" else None
            row = fit(train,val,seed,RECIPES["dropout"],dest,
                      factory=GraphUNet if key=="v1" else BandGraph,training_dataset=views)
            if views is not None:
                row.update(draws=views.draws,reflected=views.used)
            row["early"] = early(row["curve"])
            marker.write_text(json.dumps(row,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
