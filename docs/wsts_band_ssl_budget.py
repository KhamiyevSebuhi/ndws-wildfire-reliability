"""Compare equal update budgets on the fixed-band 566-window reference."""
import json
import time
from dataclasses import replace, asdict
from pathlib import Path
import torch
from .wsts_v1_bands import BandGraph, SEEDS, RECIPES, datasets, fit, combine
from .wsts_v1_ssl import pretrain, transfer, STEPS
from .wsts_798_duration import divergence

OUT = Path("runs/wsts_band_ssl_budget")
BASE = RECIPES["dropout"]
TOTAL = BASE.steps + STEPS


def recipe(ssl):
    n = BASE.steps if ssl else TOTAL
    return replace(BASE, steps=n, interval=n//4, patience=4)


def trial(train, val, seed, ssl):
    cfg = recipe(ssl)
    name = "ssl" if ssl else "direct"
    dest = OUT/name/f"seed_{seed}"
    marker = dest/"complete.json"
    if marker.exists():
        row = json.loads(marker.read_text())
        assert row["settings"] == asdict(cfg) and (dest/"best.pt").exists()
        return row
    torch.cuda.synchronize()
    start = time.perf_counter()
    history = []
    if ssl:
        history = pretrain(train[0].dataset.tensors[0], val[0].dataset.tensors[0],
                           seed, dest, factory=BandGraph)
    torch.cuda.synchronize()
    mid = time.perf_counter()
    factory = (lambda: transfer(dest/"backbone.pt",factory=BandGraph)) if ssl else BandGraph
    row = fit(train,val,seed,cfg,dest,factory=factory)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    assert row["stopped"] + (STEPS if ssl else 0) == TOTAL
    row.update(seconds=elapsed,pretrain_seconds=mid-start if ssl else 0,
               reconstruction=history,warning=divergence(row),settings=asdict(cfg))
    marker.write_text(json.dumps(row,allow_nan=False))
    return row


def main():
    train,val = datasets()
    assert train[0].dataset.tensors[0].shape[:2] == (566,10)
    report = {k:dict(seeds={}, settings=asdict(recipe(k=="ssl"))) for k in ("direct","ssl")}
    for i,seed in enumerate(SEEDS):
        for ssl in ((False,True) if i%2==0 else (True,False)):
            report["ssl" if ssl else "direct"]["seeds"][seed] = trial(train,val,seed,ssl)
    for k,v in report.items():
        v["validation"] = combine(v["seeds"],OUT/k,val)
        print(k,v["validation"],flush=True)
    (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
