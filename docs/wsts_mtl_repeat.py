"""Repeat detection as a separate training target. No changes to main evaluation."""
import copy
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset
from .wsts_h14 import h10 as h, BlurGraph, RankLoss, checkpoint
from .wsts_detection_hour import SOURCE_SETS, EXPANSION_SET
from .wsts_h7_eval import CASES

ROOT=Path("runs/wsts_mtl_repeat")
ARMS=("shared","dual")
SEEDS=(42,43,44)

class Dual(BlurGraph):
    def __init__(self):
        super().__init__()
        self.repeat_head=copy.deepcopy(self.final_conv)

    def output_logits(self,decoder,fine):
        self.repeat_logits=self.repeat_head(decoder)[:,0]
        return self.final_conv(decoder)

def repeat_target(d,folders):
    x,y,ids=d
    paths={p.stem:p for folder in folders for p in folder.glob("*_fire_*.npz") if p.stem in set(ids)}
    z=np.full_like(y,-1)
    for event in np.unique(ids):
        with np.load(paths[event]) as a:
            f=a["fire"]
            assert len(f)==14 and np.all(np.diff(a["dates"].astype("datetime64[D]"))==np.timedelta64(1,"D"))
        ix=np.flatnonzero(ids==event)
        n=0
        for t in range(4,13):
            if not f[t].any():
                continue
            r,c=(int(np.clip(np.median(v)-64,0,s-128)) for v,s in zip(np.nonzero(f[t]),f.shape[1:]))
            now,nxt=f[t:t+2,r:r+128,c:c+128]
            if not now.any():
                continue
            i=ix[n]
            n+=1
            assert np.array_equal(x[i,0],now) and np.array_equal(y[i]==-1,now)
            assert np.array_equal(y[i][~now],nxt[~now])
            z[i][now]=nxt[now]
        assert n==len(ix)
    assert np.array_equal(z!=-1,y==-1)
    print("repeat targets",len(z),int((z==1).sum()),int((z!=-1).sum()),flush=True)
    return z

def train_data():
    d=h.training()
    z=repeat_target(d,[s[0] for s in (*SOURCE_SETS,EXPANSION_SET)])
    return d,z

M2={"m2_1":(.05,.20),"m2_2":(.05,.25),"m2_3":(.05,.30),"m2_4":(.025,.25)}

M3={"m3_1":(.05,.0005),"m3_2":(.05,.001),"m3_3":(.05,.005),"m3_4":(.025,.001)}

def fit(d,z,val,key,seed,arm):
    decay=h.RECIPES["dropout"].decay
    if arm in M3:
        aux_weight,decay=M3[arm]
        dropout=.15
    elif arm in M2:
        aux_weight,dropout=M2[arm]
    else:
        aux_weight={"shared":.05,"dual":.05,"m1_010":.01,"m1_025":.025}[arm]
        dropout=h.RECIPES["dropout"].dropout
    dest=ROOT/arm/key
    marker=dest/"complete.json"
    if marker.exists():
        return
    ref=json.loads((checkpoint(key,"14.1")/"complete.json").read_text())
    cfg=replace(h.RECIPES["dropout"],dropout=dropout,decay=decay,steps=ref["stopped"],interval=ref["stopped"]//4,patience=4)
    rank=RankLoss("hybrid",seed)
    model=None
    def factory():
        nonlocal model
        model=Dual() if arm=="dual" else BlurGraph()
        return model
    def objective(logits,target,x,weight):
        y,repeat=target.unbind(1)
        active=repeat!=-1
        aux=model.repeat_logits if arm=="dual" else logits
        return rank(logits,y,x,weight)+aux_weight*F.binary_cross_entropy_with_logits(
            aux.float()[active],repeat[active].float())
    dataset=TensorDataset(torch.from_numpy(d[0]),torch.from_numpy(np.stack([d[1],z],1)))
    row=h.fit(h.prepare(d),val,seed,cfg,dest,factory=factory,training_dataset=dataset,objective=objective)
    assert row["stopped"]==cfg.steps and rank.empty==ref["empty_batches"]
    row.update(decay=cfg.decay,dropout=cfg.dropout,aux_weight=aux_weight,warning=h.divergence(row),empty_batches=rank.empty)
    marker.write_text(json.dumps(row,indent=2,allow_nan=False))

if __name__=="__main__":
    d,z=train_data()
    v=h.load(h.DATA,(2018,),12,h.WIND)
    assert set(v[2]).isdisjoint(d[2])
    val=h.prepare(v)
    for i,held in enumerate(h.event_folds(d[2])):
        key=f"fold_{i}"
        assert sorted(set(d[2][held]))==json.loads((h.OOF/key/"events.json").read_text())["held"]
        for arm in ARMS:
            fit(tuple(a[~held] for a in d),z[~held],val,key,48,arm)
    for seed in SEEDS:
        for arm in ARMS:
            fit(d,z,val,f"seed_{seed}",seed,arm)
