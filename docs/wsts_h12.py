"""H12 ranking inside (5,15] and (15,infinity) distance bands."""
import json
from dataclasses import replace
from pathlib import Path

from src.wsts_ranking import DistanceRankLoss
from . import wsts_h10 as h10

OUT = Path("runs/wsts_h12")
MODES = ("hybrid", "distance")


def checkpoint(key, mode):
    return (h10.OUT if mode == "hybrid" else OUT) / key / mode


def run(data, val, key, seed, interval):
    cfg = replace(h10.RECIPES["dropout"], steps=4*interval, interval=interval, patience=4)
    dest = checkpoint(key, "distance")
    marker = dest / "complete.json"
    if not marker.exists():
        objective = DistanceRankLoss(seed)
        row = h10.fit(h10.prepare(data), val, seed, cfg, dest,
                      factory=h10.BandGraph, objective=objective)
        row.update(band_batches=objective.counts, empty_batches=objective.empty,
                   warning=h10.divergence(row), rank_weight=objective.rank_weight)
        assert sum(objective.counts.values()) == cfg.steps
        marker.write_text(json.dumps(row, indent=2, allow_nan=False))
    roots = {"standard": h10.STANDARD/key, **{a: checkpoint(key,a) for a in MODES}}
    rows = {k: json.loads((p/"complete.json").read_text()) for k,p in roots.items()}
    assert all(r["stopped"] == cfg.steps for r in rows.values())
    return rows


if __name__ == "__main__":
    h10.main(run, OUT)
