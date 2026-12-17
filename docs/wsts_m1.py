"""M1. Keep the matched H14.1 recipe and the original Shared targets."""
import json
from .wsts_mtl_repeat import fit, h, train_data

ARMS=("m1_010","m1_025")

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
    for seed in range(42,48):
        for arm in ARMS:
            fit(d,z,val,f"seed_{seed}",seed,arm)
