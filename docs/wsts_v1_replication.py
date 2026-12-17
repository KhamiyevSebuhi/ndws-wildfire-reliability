"""Matched replication of H4 + H6 input-only and base with three additional seeds."""
import json
from pathlib import Path
import numpy as np
from .wsts_hour_graph import (OUT as OLD, GraphUNet, load, CONTROL, STEPS, DATA, WIND,
                              describe, train_variant, DEVICE, SOURCE_SETS, EXPANSION_SET)
from .wsts_full_distance import MODEL

OUT = Path("runs/wsts_v1_replication")
EXTRA = (45,46,47)


def train():
    parts = [load(*args) for args in (*SOURCE_SETS, EXPANSION_SET)]
    training = tuple(np.concatenate(a) for a in zip(*parts))
    del parts
    validation = load(DATA,(2018,),12,WIND)
    assert describe(training) == json.loads((CONTROL/"summary.json").read_text())["train"]
    assert training[0][:,9].any()
    for mode, factory in (("graph", GraphUNet), ("base", MODEL)):
        if mode=="base":
            training[0][:,9] = 0
            validation[0][:,9] = 0
        for seed in EXTRA:
            dest = OUT/mode/f"seed_{seed}"
            dest.mkdir(exist_ok=True,parents=True)
            print(mode, seed, flush=True)
            train_variant(5,training,validation,DEVICE,seed=seed,out=dest,max_steps=STEPS,
                          model_factory=factory)
    (OUT/"training.json").write_text(json.dumps(describe(training)))


if __name__=="__main__":
    train()
