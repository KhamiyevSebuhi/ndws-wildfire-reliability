"""Compare event and half-event sampling with the H5 standard rerun."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from .wsts_h5 import (OUT as STANDARD, OOF, training, event_folds, BandGraph,
                       load, DATA, WIND, prepare, RECIPES, fit, divergence)

OUT = Path("runs/wsts_h6")
ARMS = {"event":1., "hybrid":.5}


class EventSampler:
    """Randomized systematic counts then a uniform shuffle per epoch."""
    def __init__(self,ids,fraction,seed,batch_size=1):
        self.batch_size = batch_size
        if not len(ids) or not 0<=fraction<=1:
            raise ValueError("Need windows and a fraction between zero and one")
        self.names,self.group,counts = np.unique(ids,return_inverse=True,return_counts=True)
        self.group = self.group.ravel()
        self.p = (1-fraction)/len(ids) + fraction/(len(counts)*counts[self.group])
        self.rng = np.random.default_rng(seed)
        self.draws = np.zeros(len(ids),dtype=int)

    def __len__(self):
        return len(self.p)//self.batch_size*self.batch_size

    def __iter__(self):
        n = len(self.p)
        # Each window gets floor or ceil of its expected multiplicity.
        perm = self.rng.permutation(n)
        edges = np.cumsum(self.p[perm])
        edges[-1] = 1.
        idx = perm[np.searchsorted(edges,(np.arange(n)+self.rng.random())/n,side="right")]
        self.rng.shuffle(idx)
        for j in idx[:len(self)]:
            self.draws[j] += 1
            yield int(j)


def trial(train,val,ids,key,seed,interval,arm):
    dest = OUT/key/arm
    marker = dest/"complete.json"
    if marker.exists():
        return json.loads(marker.read_text())
    cfg = replace(RECIPES["dropout"],steps=4*interval,interval=interval,patience=4)
    sampler = EventSampler(ids,ARMS[arm],seed,batch_size=8)
    row = fit(train,val,seed,cfg,dest,factory=BandGraph,sampler=sampler)
    assert row["stopped"]==cfg.steps and sampler.draws.sum()==8*cfg.steps
    counts = np.bincount(sampler.group,weights=sampler.draws).astype(int)
    row.update(warning=divergence(row),draws=dict(zip(sampler.names.tolist(),counts.tolist())),
               windows_seen=int((sampler.draws>0).sum()))
    marker.write_text(json.dumps(row,indent=2,allow_nan=False))
    return row


def run(data,val,key,seed,interval):
    train = prepare(data)
    control = json.loads((STANDARD/key/"complete.json").read_text())
    assert control["stopped"]==4*interval
    result = {"standard":control}
    for arm in ARMS:
        result[arm] = trial(train,val,data[2],key,seed,interval,arm)
    return result


def main():
    data = training()
    ids = data[2]
    validation = load(DATA,(2018,),12,WIND)
    assert set(ids).isdisjoint(validation[2])
    val = prepare(validation)
    report = {}
    for i,held in enumerate(event_folds(ids)):
        key = f"fold_{i}"
        assert json.loads((OOF/key/"events.json").read_text())==dict(
            held=sorted(set(ids[held].tolist())),train=sorted(set(ids[~held].tolist())))
        report[key] = run(tuple(a[~held] for a in data),val,key,48,round(170*(~held).mean()))
        (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    for seed in range(42,48):
        key = f"seed_{seed}"
        report[key] = run(data,val,key,seed,170)
        (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
