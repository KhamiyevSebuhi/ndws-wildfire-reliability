"""H5: controlled five-day temporal bottleneck experiments."""
import json
import numpy as np
from functools import partial
from pathlib import Path

from src.models.temporal_residual import TemporalResidualUNet
from .wsts_full_distance import (CONTROL, SEEDS, STEPS, DATA, WIND, describe, load, train_variant,
                                 DEVICE, SOURCE_SETS, EXPANSION_SET)

OUT = Path("runs/wsts_convgru")
MODES = ("gru", "mean", "concat")


def train():
    parts = [load(*args, full=False) for args in (*SOURCE_SETS, EXPANSION_SET)]
    training = tuple(np.concatenate(a) for a in zip(*parts))
    del parts
    validation = load(DATA,(2018,),12,WIND,False)
    assert describe(training) == json.loads((CONTROL/"summary.json").read_text())["train"]
    assert not training[0][:,9].any()
    for mode in MODES:
        for seed in SEEDS:
            dest = OUT/mode/f"seed_{seed}"
            dest.mkdir(exist_ok=True,parents=True)
            print(mode,seed,flush=True)
            train_variant(5,training,validation,DEVICE,seed=seed,out=dest,max_steps=STEPS,
                          model_factory=partial(TemporalResidualUNet,mode))
    (OUT/"training.json").write_text(json.dumps(describe(training)))


if __name__ == "__main__":
    train()
