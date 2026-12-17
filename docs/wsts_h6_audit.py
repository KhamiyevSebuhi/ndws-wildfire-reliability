"""Audit actual event counts and training-validation divergence."""
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from .wsts_h6 import OUT, OOF, ARMS


def standard_counts(ids,seed,steps):
    loader = DataLoader(range(len(ids)),batch_size=8,shuffle=True,drop_last=True,
                        generator=torch.Generator().manual_seed(seed))
    idx = []
    while len(idx)<steps*8:
        for batch in loader:
            idx.extend(batch.tolist())
            if len(idx)==steps*8:
                break
    names,counts = np.unique(ids[idx],return_counts=True)
    return dict(zip(names.tolist(),counts.tolist()))


def audit():
    with np.load(OOF/"oof.npz") as f:
        ids = f["ids"]
    records = json.loads((OUT/"training.json").read_text())
    results = {}
    for arm in ("standard",*ARMS):
        values = []
        for seed in range(42,48):
            row = records[f"seed_{seed}"][arm]
            draws = standard_counts(ids,seed,680) if arm=="standard" else row["draws"]
            assert set(draws)==set(ids) and sum(draws.values())==5440
            n = np.array(list(draws.values()))
            a,b = row["curve"][-2:]
            chosen = next(r for r in row["curve"] if r["step"]==row["selected"])
            values.append(dict(seed=seed,selected=row["selected"],minimum=int(n.min()),maximum=int(n.max()),
                cv=float(n.std()/n.mean()),warning=row["warning"],
                train=chosen["train"]["ap"],val=chosen["val"]["ap"],val_loss=chosen["val"]["loss"],
                terminal=b["val"]["ap"],ap_train_change=b["train"]["ap"]-a["train"]["ap"],
                ap_val_change=b["val"]["ap"]-a["val"]["ap"],
                bce_train_change=b["train"]["loss"]-a["train"]["loss"],
                bce_val_change=b["val"]["loss"]-a["val"]["loss"]))
        results[arm]=values
        print(arm,{k:round(float(np.mean([r[k] for r in values])),6) for k in values[0]})
        print("flagged",[r["seed"] for r in values if r["warning"]])
    (OUT/"audit.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    audit()
