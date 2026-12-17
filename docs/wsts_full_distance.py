"""H3. Full-event distance input with the original crop and a fixed evaluation mask."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .final_benchmark import (CONTROL, MODEL, SEEDS, STEPS, DATA_2016, DATA_2022, DATA_2023,
    NEW_2023, WIND, far_mask, past_fire, tensors, predict, rank_metrics, average_precision, verify_sample)
from .wsts_temporal_pilot import describe, load_windows, train_variant, DATA
from .wsts_wind_transfer import SOURCE_SETS, EXPANSION_SET
from .wsts_risk_bootstrap import resample

OUT = Path("runs/wsts_full_distance")
DEVICE = torch.device("cuda")


def load(folder, years, n, wind=WIND, full=True):
    data = load_windows(years,n,data_dir=folder,wind_dir=wind,full_distance=full)
    data[0][:,9] = 0
    return data


def train():
    parts = [load(*args) for args in (*SOURCE_SETS, EXPANSION_SET)]
    training = tuple(np.concatenate(a) for a in zip(*parts))
    del parts
    validation = load(DATA,(2018,),12)
    assert describe(training)==json.loads((CONTROL/"summary.json").read_text())["train"]
    for seed in SEEDS:
        dest = OUT/f"seed_{seed}"
        dest.mkdir(exist_ok=True,parents=True)
        print("Full distance",seed,flush=True)
        train_variant(5,training,validation,DEVICE,seed=seed,out=dest,max_steps=STEPS,model_factory=MODEL)
    return describe(training)


def infer(data, folder):
    model = MODEL().to(DEVICE)
    model.load_state_dict(torch.load(folder/"5_day.pt",map_location="cpu",weights_only=True))
    return predict(model,DataLoader(tensors(*data[:2],5),batch_size=8),DEVICE,torch.cuda.is_bf16_supported())


if __name__=="__main__":
    (OUT.parent).mkdir(exist_ok=True)
    stats = train()
    (OUT/"training.json").write_text(json.dumps(stats))
