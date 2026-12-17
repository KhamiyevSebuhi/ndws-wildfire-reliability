"""Uniform online parameter averaging over the last quarter of a fixed training run."""
from dataclasses import replace
from pathlib import Path
import json
import torch
from torch import nn
from .wsts_h1_history import training, OOF, prepare, event_folds
from .wsts_hybrid_oof import load, DATA, WIND, fit, RECIPES, BandGraph, DEVICE
from .wsts_graph_replication import folder
from .wsts_v1_regularization import measure
from .wsts_798_duration import divergence

OUT = Path("runs/wsts_h5")


class LateMean:
    def __init__(self,start):
        self.start = start
        self.n = 0
        self.mean = {}

    @torch.no_grad()
    def __call__(self,model,step):
        if step<=self.start:
            return
        self.n += 1
        for name,p in model.named_parameters():
            if self.n==1:
                self.mean[name] = p.detach().float().clone()
            else:
                self.mean[name].lerp_(p.detach().float(),1/self.n)


@torch.no_grad()
def refresh(model,loader,device):
    model.eval()
    layers = [m for m in model.modules() if isinstance(m,nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in layers]
    for m in layers:
        m.reset_running_stats()
        m.train()
    seen = 0
    for x,_ in loader:
        seen += len(x)
        for m in layers:
            m.momentum = len(x)/seen
        model(x.to(device))
    assert seen==len(loader.dataset) and seen>0
    for m,momentum in zip(layers,saved):
        m.momentum = momentum
    return model.eval()


def read(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def trial(train,val,key,seed,root,interval):
    dest = OUT/key
    marker = dest/"complete.json"
    if marker.exists():
        return json.loads(marker.read_text())
    cfg = replace(RECIPES["dropout"],steps=4*interval,interval=interval,patience=4)
    avg = LateMean(3*interval)
    row = fit(train,val,seed,cfg,dest,factory=BandGraph,after_step=avg)
    assert avg.n==interval
    row.update(count=avg.n,warning=divergence(row))
    original,selected = read(root/"best.pt"),read(dest/"best.pt")
    row["same"] = all(torch.equal(v,original[k]) for k,v in selected.items())
    weight = torch.tensor(20.,device=DEVICE)
    model = BandGraph().to(DEVICE)
    for arm in ("bn","mean"):
        model.load_state_dict(selected)
        if arm=="mean":
            missing,extra = model.load_state_dict(avg.mean,strict=False)
            assert not extra and set(missing).issubset(dict(model.named_buffers()))
        refresh(model,train[0],DEVICE)
        torch.save(model.state_dict(),dest/f"{arm}.pt")
        row[arm] = {name:measure(model,data,weight,torch.cuda.is_bf16_supported())[0]
                    for name,data in (("train",train),("val",val))}
    marker.write_text(json.dumps(row,indent=2,allow_nan=False))
    print(key,row["same"],row["warning"],row["bn"]["val"]["ap"],row["mean"]["val"]["ap"],flush=True)
    return row


def main():
    data = training()
    ids = data[2]
    validation = load(DATA,(2018,),12,WIND)
    assert set(ids).isdisjoint(validation[2])
    val = prepare(validation)
    report = {}
    for i,held in enumerate(event_folds(ids)):
        key = f"fold_{i}"
        root = OOF/key
        assert json.loads((root/"events.json").read_text())==dict(
            held=sorted(set(ids[held].tolist())),train=sorted(set(ids[~held].tolist())))
        train = prepare(tuple(a[~held] for a in data))
        report[key] = trial(train,val,key,48,root,round(170*(~held).mean()))
    train = prepare(data)
    for seed in range(42,48):
        key = f"seed_{seed}"
        report[key] = trial(train,val,key,seed,folder("bands",seed),170)
        (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
