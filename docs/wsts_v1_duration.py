"""V1 duration study. Select duration on 2018 validation only."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .wsts_hour_graph import GraphUNet, load, CONTROL, DATA, WIND, describe, DEVICE, SOURCE_SETS, EXPANSION_SET
from .wsts_full_distance import tensors, far_mask, past_fire, average_precision, rank_metrics
from .wsts_temporal_pilot import spread_bce

OUT = Path("runs/wsts_v1_duration")
SEEDS = tuple(range(42,48))
CANDIDATES = (680,1360,2040)
CHECKS = tuple(range(340,2041,340))


def prepare(data):
    x,y,_ = data
    mask = far_mask(data) & ~past_fire(data)
    return DataLoader(tensors(x,y,5),batch_size=8), y, mask


@torch.inference_mode()
def measure(model, dataset, weight, amp):
    loader, y, mask = dataset
    model.eval()
    loss = torch.zeros((),device=DEVICE,dtype=torch.float64)
    predictions = []
    for x,t in loader:
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
            logits = model(x.to(DEVICE))[:,0].float()
        target = t.to(DEVICE)
        valid = target != -1
        pixel_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, (target==1).float(),pos_weight=weight,reduction="none")
        loss += (pixel_loss*valid).sum(dtype=torch.float64)
        predictions.append(logits.sigmoid().cpu().numpy())
    s = np.concatenate(predictions)
    assert np.isfinite(s).all()
    return dict(loss=loss.item()/int((y!=-1).sum()),ap=average_precision(s[mask],y[mask]==1),
                all_new=average_precision(s[y!=-1],y[y!=-1]==1)),s


def run(seed, train, val):
    folder = OUT/f"seed_{seed}"
    folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    batches = DataLoader(train[0].dataset,batch_size=8,shuffle=True,drop_last=True,
                         generator=torch.Generator().manual_seed(seed))
    model = GraphUNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    weight = torch.tensor(20.,device=DEVICE)
    amp = torch.cuda.is_bf16_supported()
    step = 0
    rows = {}
    while step < CHECKS[-1]:
        model.train()
        for x,y in batches:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
                logits = model(x.to(DEVICE))[:,0]
            loss = spread_bce(logits,y.to(DEVICE),weight)
            loss.backward()
            opt.step()
            step += 1
            if step not in CHECKS:
                continue
            tr,_ = measure(model,train,weight,amp)
            va,scores = measure(model,val,weight,amp)
            rows[step] = dict(train=tr,val=va)
            np.save(folder/f"val_{step}.npy",scores)
            if step in CANDIDATES:
                torch.save(model.state_dict(),folder/f"step_{step}.pt")
            (folder/"curve.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
            print(seed,step,*(round(m[k],6) for k in ("loss","ap") for m in (tr,va)),flush=True)
            model.train()
            if step==CHECKS[-1]:
                break
    return rows


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    parts = [load(*spec) for spec in (*SOURCE_SETS, EXPANSION_SET)]
    training = tuple(np.concatenate(a) for a in zip(*parts))
    del parts
    validation = load(DATA,(2018,),12,WIND)
    assert describe(training)==json.loads((CONTROL/"summary.json").read_text())["train"]
    assert set(training[2]).isdisjoint(validation[2])
    train,val = prepare(training),prepare(validation)
    _,y,mask = val
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    report = dict(training=describe(training),validation=describe(validation),candidates=CANDIDATES,
                  seed_curves={},summary={})
    rows = report["seed_curves"]
    for seed in SEEDS:
        rows[seed] = run(seed,train,val)
    for step in CHECKS:
        avg = {split:{k:float(np.mean([rows[i][step][split][k] for i in SEEDS]))
                      for k in ("loss","ap","all_new")} for split in ("train","val")}
        scores = np.mean([np.load(OUT/f"seed_{seed}"/f"val_{step}.npy") for seed in SEEDS],0,dtype=float)
        avg["ensemble"] = rank_metrics(scores,y,mask,order)
        avg["ensemble"]["all_new"] = average_precision(scores[y!=-1],y[y!=-1]==1)
        report["summary"][step] = avg
    report["selected"] = max(CANDIDATES,key=lambda t:report["summary"][t]["ensemble"]["ap"])
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("Validation selection",report["selected"])


if __name__=="__main__":
    main()
