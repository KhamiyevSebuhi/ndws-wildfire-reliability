"""More events versus more updates for the unchanged M3.4 network."""
from pathlib import Path
import hashlib
import json
from dataclasses import replace
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset
from .wsts_mtl_repeat import h, ROOT, BlurGraph, RankLoss, repeat_target, SOURCE_SETS, EXPANSION_SET
from .wsts_v1_fetch_expansion import STAGES

# windows, total new updates, starting LR, warm start
ARMS={"more680":(798,680,.001,False),"more960":(798,960,.001,False),
      "warm566":(566,280,.0001,True),"warm798":(798,280,.0001,True)}
OUT=ROOT/"more_results"

def dataset():
    orig=h.training()
    parts=[orig]+[h.load(stage,(2019,2021),20,stage) for stage in STAGES]
    d=tuple(np.concatenate(v) for v in zip(*parts))
    del parts
    x,y,ids=d
    assert len(y)==798 and len(set(ids))==132 and len(set(ids[:566]))==95
    assert set(ids[:566]).isdisjoint(ids[566:])
    assert np.isfinite(x).all() and x.shape==(798,10,128,128)
    folders=[s[0] for s in (*SOURCE_SETS,EXPANSION_SET)]+STAGES
    z=repeat_target(d,folders)
    validation=h.load(h.DATA,(2018,),12,h.WIND)
    held=set(validation[2])
    for path in Path("runs/wsts_ensemble_dev").glob("*/labels.npz"):
        with np.load(path) as a:
            held.update(a["ids"].tolist())
    assert not set(ids)&held
    seen={}
    for folder in folders:
        for path in folder.glob("*_fire_*.npz"):
            if path.stem not in ids:
                continue
            with np.load(path) as rec:
                digest=hashlib.sha256(rec["dates"].astype("datetime64[D]").tobytes()+rec["fire"].tobytes()).hexdigest()
            assert digest not in seen,(path,seen.get(digest))
            seen[digest]=path.stem
    assert len(seen)==132
    hashes=[hashlib.sha256(v.tobytes()).digest() for v in x]
    for i in range(566,798):
        if hashes[i] in hashes[:566]:
            j=hashes.index(hashes[i])
            print("duplicate",i,ids[i],j,ids[j],np.array_equal(y[i],y[j]),x[i,0].sum(),(y[i]==1).sum(),flush=True)
    print("unique",len(set(hashes[:566])),len(set(hashes[566:])),len(set(hashes)),flush=True)
    np.savez(ROOT/"more_audit_tmp.npz",x=x,y=y,ids=ids,z=z)
    assert not set(hashes[:566])&set(hashes[566:])
    mask=h.prepare(d)[2]
    audit={}
    for key,ix in [("original",slice(566)),("added",slice(566,None))]:
        p=(y[ix]==1)&mask[ix]
        audit[key]=dict(events=sorted(set(ids[ix].tolist())),windows=len(y[ix]),pixels=int(mask[ix].sum()),
            positives=int(p.sum()),far=int((p&(x[ix,1]<1/16)).sum()),positive_events=len(set(ids[ix][p.any((1,2))])))
        print(key,len(audit[key]["events"]),{k:v for k,v in audit[key].items() if k!="events"},flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))
    return d,z,h.prepare(validation)

def trial(data,z,val,arm,seed):
    n,steps,lr,warm=ARMS[arm]
    dest=ROOT/arm/f"seed_{seed}"
    marker=dest/"complete.json"
    if marker.exists():
        assert json.loads(marker.read_text())["settings"]==list(ARMS[arm])
        return
    d=tuple(v[:n] for v in data)
    source=ROOT/"m3_4"/f"seed_{seed}"/"step_680.pt"
    def factory():
        model=BlurGraph()
        if warm:
            model.load_state_dict(torch.load(source,map_location="cpu",weights_only=True))
        return model
    run_seed=seed+1000 if warm else seed
    rank=RankLoss("hybrid",run_seed)
    def objective(logits,target,x,weight):
        y,repeat=target.unbind(1)
        active=repeat!=-1
        return rank(logits,y,x,weight)+.025*F.binary_cross_entropy_with_logits(
            logits.float()[active],repeat[active].float())
    cfg=replace(h.RECIPES["dropout"],decay=.001,dropout=.15,steps=steps,interval=steps//4,patience=4)
    tr=TensorDataset(torch.from_numpy(d[0]),torch.from_numpy(np.stack([d[1],z[:n]],1)))
    row=h.fit(h.prepare(d),val,run_seed,cfg,dest,factory=factory,training_dataset=tr,objective=objective,lr_start=lr)
    assert row["stopped"]==steps
    row.update(settings=ARMS[arm],seed=run_seed,warning=h.divergence(row),source=str(source) if warm else None)
    marker.write_text(json.dumps(row,indent=2,allow_nan=False))

if __name__=="__main__":
    d,z,v=dataset()
    for seed in range(42,48):
        for arm in ARMS:
            trial(d,z,v,arm,seed)
