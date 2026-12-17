"""One change per H12 experiment with the original validation rule."""
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import sys

from src.wsts_ranking import DistanceRankLoss, CombinedRankLoss
from . import wsts_h12 as base

h10 = base.h10
OUT = Path("runs/wsts_h12_sweep")
VARIANTS = ("12.1", "12.2", "12.3", "12.4")


def checkpoint(key, mode):
    if mode in base.MODES:
        return base.checkpoint(key, mode)
    return OUT/mode/key/"distance"


def recipe(mode, seed, interval):
    assert mode in VARIANTS
    cfg = replace(h10.RECIPES["dropout"], steps=4*interval, interval=interval, patience=4)
    if mode == "12.1":
        cfg = replace(cfg, dropout=.25)
    if mode == "12.2":
        cfg = replace(cfg, decay=.001)
    obj = CombinedRankLoss(seed) if mode=="12.4" else DistanceRankLoss(seed, .10 if mode=="12.3" else .25)
    return cfg, obj


def run(mode, data, val, key, seed, interval):
    cfg, obj = recipe(mode, seed, interval)
    dest = checkpoint(key, mode)
    marker = dest/"complete.json"
    reference = json.loads((checkpoint(key,"distance")/"complete.json").read_text())
    if marker.exists():
        return json.loads(marker.read_text())
    row = h10.fit(h10.prepare(data), val, seed, cfg, dest, factory=h10.BandGraph, objective=obj)
    row.update(band_batches=obj.counts, warning=h10.divergence(row), band_weight=obj.rank_weight,
               global_weight=.125 if mode=="12.4" else 0., dropout=cfg.dropout, decay=cfg.decay)
    assert row["stopped"] == reference["stopped"] == cfg.steps
    assert obj.counts == reference["band_batches"]
    marker.write_text(json.dumps(row, indent=2, allow_nan=False))
    return row


if __name__=="__main__":
    for mode in sys.argv[1:] or VARIANTS:
        h10.main(partial(run, mode), OUT/mode)
