"""Weaker auxiliary count supervision on the 566-window fixed-band graph."""
from dataclasses import asdict
import json
from pathlib import Path
from .wsts_v1_count_pairs import (BandGraph, SEEDS, RECIPES, datasets, fit, combine,
                                  count_loss, OUT as PRIOR)
from .wsts_798_duration import divergence

OUT = Path("runs/wsts_band_count_light")


def light_count(logits, labels, inputs):
    return 0.1 * count_loss(logits, labels, inputs)


def main():
    train, val = datasets()
    cfg = RECIPES["dropout"]
    old = json.loads((PRIOR/"training.json").read_text())
    report = {k:old[k] for k in ("bands","bands_count")}
    assert all(v["settings"]==asdict(cfg) for v in report.values())
    assert len(train[0].dataset)==566
    folder = OUT/"light"
    rows = {}
    for seed in SEEDS:
        dest = folder/f"seed_{seed}"
        marker = dest/"complete.json"
        if not marker.exists():
            row = fit(train,val,seed,cfg,dest,factory=BandGraph,auxiliary=light_count)
            marker.write_text(json.dumps(row,allow_nan=False))
        rows[seed] = json.loads(marker.read_text())
    report["light"] = dict(settings=asdict(cfg),seeds=rows,validation=combine(rows,folder,val),
                           count_weight=.001)
    for key,v in report.items():
        v["warnings"] = [s for s,r in v["seeds"].items() if divergence(r)]
        print(key,v["validation"]["ap"],v["warnings"],flush=True)
    (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
