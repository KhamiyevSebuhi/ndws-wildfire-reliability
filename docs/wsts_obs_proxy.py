"""Q1 proxy only. Five causal VIIRS reflectance invalidity flags, no label changes."""
from pathlib import Path
from dataclasses import replace
import json
import numpy as np
import torch
from . import wsts_h6 as h
from .wsts_detection_hour import CACHE, load_windows, SOURCE_SETS, EXPANSION_SET
from .wsts_h7_eval import ap, CASES
from .wsts_independent_eval import paired_ap
from src.evaluate_spread import top_one_percent

OUT=Path("runs/wsts_q1_reflectance")
HIST=h.DATA/"vegetation_daily_history"

class Obs(h.BandGraph):
    def __init__(self):
        super().__init__()
        layer=self.downs[0].conv[0]
        assert layer.in_channels==10
        layer.in_channels=15
        layer.weight=torch.nn.Parameter(torch.nn.functional.pad(layer.weight,(0,0,0,0,0,5)))

    def forward(self,x):
        return self.forward_graph(x,x[:,:10])

def load(folder,years,n,wind=h.WIND):
    x,y,ids=load_windows(years,n,data_dir=folder,wind_dir=wind,hour_dir=CACHE,
        environment="vegetation_history",vegetation_dir=HIST)
    assert x.shape[1]==25
    q=x[:,12::3]
    assert np.isin(q,[0,1]).all() and q.shape[1]==5
    return np.concatenate([x[:,:10],1-q],1),y,ids

def data():
    parts=[load(*s) for s in (*SOURCE_SETS,EXPANSION_SET)]
    train=tuple(np.concatenate(v) for v in zip(*parts))
    del parts
    val=load(h.DATA,(2018,),12)
    for d,file in [(train,h.OOF/"oof.npz"),(val,Path("runs/wsts_ensemble_dev/validation/labels.npz"))]:
        x,y,ids=d
        with np.load(file) as a:
            for k,v in zip(("y","ids","mask"),(y,ids,h.prepare(d)[2])):
                assert np.array_equal(a[k],v),k
        q=x[:,10:]
        print(file,q.mean((0,2,3)),(q.mean((2,3))==1).sum(),flush=True)
    assert set(train[2]).isdisjoint(val[2])
    return train,val

def subset(d,ix):
    return tuple(a[ix] for a in d)

if __name__=="__main__":
    d,v=data()
    torch.manual_seed(48)
    b=h.BandGraph().eval()
    torch.manual_seed(48)
    q=Obs().eval()
    with torch.no_grad():
        x=torch.from_numpy(v[0][:2])
        torch.testing.assert_close(q(x),b(x[:,:10]),atol=1e-5,rtol=1e-5)
    print("initial equality verified",flush=True)
    for i,held in enumerate(h.event_folds(d[2])):
        key=f"fold_{i}"
        ref=json.loads((h.STANDARD/key/"complete.json").read_text())
        assert sorted(set(d[2][held]))==json.loads((h.OOF/key/"events.json").read_text())["held"]
        dest=OUT/key
        marker=dest/"complete.json"
        if not marker.exists():
            cfg=replace(h.RECIPES["dropout"],steps=ref["stopped"],interval=ref["stopped"]//4,patience=4)
            row=h.fit(h.prepare(subset(d,~held)),h.prepare(v),48,cfg,dest,factory=Obs)
            row["warning"]=h.divergence(row)
            marker.write_text(json.dumps(row,indent=2))
