"""Paired H1.1 replication on NDWS only. Run from the repository root."""
from pathlib import Path
import json
import yaml
import torch
from torch.utils.data import DataLoader, TensorDataset
from src import train as training
from .ndws_32952_compare import BASE, OUT, read

ROOT = OUT/"h11_ndws"
SEEDS = (43,44,45)

def path(seed,h1):
    if seed == 42:
        return OUT/"h1_ndws" if h1 else BASE
    if not h1 and seed in (43,44):
        return Path("runs/aux_count_confirmation")/f"aux_count_seed_{seed}"
    return ROOT/f"{'h1' if h1 else 'base'}_{seed}"

def config(seed,h1):
    cfg=yaml.safe_load((BASE/"config.yaml").read_text())
    cfg.update(seed=seed,run_dir=path(seed,h1).as_posix(),epochs=10,patience=10)
    if h1:
        cfg["encoder_fusion"]="fire_environment_gate"
    return cfg

def verify(seed,h1):
    folder=path(seed,h1)
    actual=yaml.safe_load((folder/"config.yaml").read_text())
    expected=config(seed,h1)
    assert actual["epochs"]>=10 and actual["patience"]>=10
    actual.update(epochs=10,patience=10)
    assert expected==actual,(expected,actual)
    m=read(folder/"metrics.json")
    assert len(m["history"])>=10
    assert m["best_new_epoch"] == max(m["history"][:10],key=lambda t:t["val"]["selection_ap_new"])["epoch"]
    for f in ("val_pred.npy","best.pt"):
        assert (folder/"selected_by_ap_new"/f).is_file()

def cached_data():
    # No stochastic transforms. Cache the exact dataset outputs once on CPU.
    cfg=config(43,True)
    assert not cfg["crop_size"] and not cfg.get("east_west_flip") and not cfg.get("translate_pixels")
    original=training.make_loaders(cfg,list(range(12)),torch.device("cpu"),1)
    cache={}
    for split,loader in original.items():
        ds=loader.dataset
        parts=[torch.empty((len(ds),*t.shape),dtype=t.dtype) for t in ds[0]]
        offset=0
        for batch in DataLoader(ds,batch_size=64,num_workers=0):
            for buf,t in zip(parts,batch):
                buf[offset:offset+len(t)].copy_(t)
            offset+=len(batch[0])
        assert offset==len(ds)
        cache[split]=TensorDataset(*parts)
        for i in (0,123,len(ds)-1):
            assert all(torch.equal(a,b) for a,b in zip(ds[i],cache[split][i]))
        print(split,offset,flush=True)
    def loaders(cfg,channels,device,epoch):
        g=torch.Generator().manual_seed(cfg["seed"]+epoch-1)
        return {s:DataLoader(ds,batch_size=cfg["batch_size"],shuffle=s=="train",
                generator=g if s=="train" else None,drop_last=s=="train",num_workers=0,pin_memory=True)
                for s,ds in cache.items()}
    for seed in SEEDS:
        ref=training.make_loaders(config(seed,True),list(range(12)),torch.device("cpu"),1)["train"]
        new=loaders(config(seed,True),None,None,1)["train"]
        for loader in (ref,new):
            torch.empty((),dtype=torch.int64).random_(generator=loader.generator)
        assert list(ref.batch_sampler)==list(new.batch_sampler)
    return loaders

if __name__=="__main__":
    torch.set_num_threads(3)
    for seed in (43,44):
        verify(seed,False)
    training.make_loaders=cached_data()
    for seed,h1 in [(43,True),(44,True),(45,False),(45,True)]:
        folder=path(seed,h1)
        print(folder,flush=True)
        if not (folder/"metrics.json").is_file():
            training.train(config(seed,h1),resume=(folder/"last.pt").is_file())
        verify(seed,h1)
