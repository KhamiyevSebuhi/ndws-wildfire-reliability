"""V1 neighbourhood and loss ablations."""
import json
import numpy as np
from functools import partial
from pathlib import Path

from src.models.v1_ablation import V1Ablation, count_loss
from .wsts_full_distance import (CONTROL, SEEDS, STEPS, DATA, WIND, describe, train_variant,
                                 DEVICE, SOURCE_SETS, EXPANSION_SET)

from .wsts_detection_hour import load

OUT = Path("runs/wsts_v1_ablation")
MODES = ("adaptive", "multiscale", "count")


def train():
    parts = [load(*args) for args in (*SOURCE_SETS, EXPANSION_SET)]
    training = tuple(np.concatenate(a) for a in zip(*parts))
    del parts
    validation = load(DATA,(2018,),12,WIND)
    assert describe(training) == json.loads((CONTROL/"summary.json").read_text())["train"]
    assert training[0][:,9].any()
    for mode in MODES:
        for seed in SEEDS:
            dest = OUT/mode/f"seed_{seed}"
            dest.mkdir(exist_ok=True,parents=True)
            print(mode,seed,flush=True)
            train_variant(5,training,validation,DEVICE,seed=seed,out=dest,max_steps=STEPS,
                          model_factory=partial(V1Ablation,mode),
                          extra_objective=count_loss if mode=="count" else None)
    (OUT/"training.json").write_text(json.dumps(describe(training)))


if __name__ == "__main__":
    train()
