"""Historical source coverage with the same masks, labels and ranking as BandGraph."""
import json
import numpy as np
from scipy.ndimage import distance_transform_edt
from .wsts_ssl_replicate_eval import (load,prepare,metrics,CACHE,DATA,WIND,
    NEW_2023,DATA_2023,DATA_2022,DATA_2016)


def proximity(history):
    result = np.zeros(history.shape,dtype=float)
    for i,a in enumerate(history):
        if a.any():
            result[i] = 1/(1+distance_transform_edt(~a))
    return result


def main():
    rows = {}
    for name,(path,wind,year) in {"2023_remaining":(NEW_2023,NEW_2023,2023),
            "validation":(DATA,WIND,2018),"2023_original":(DATA_2023,DATA_2023,2023),
            "2022":(DATA_2022,WIND,2022),"2016":(DATA_2016,DATA_2016,2016)}.items():
        n = 12 if name=="validation" else len(list(path.glob(f"{year}_fire_*.npz")))
        data = load(path,(year,),n,wind)
        x,_,ids = data
        _,y,mask = prepare(data)
        truth = y[mask]==1
        p = x[:,1][mask]
        order = np.random.default_rng(42).permutation(len(p))
        old = (x[:,2:6]>0).any(1)
        hist = proximity(old)[mask]
        five = proximity(old | (x[:,0]>0))[mask]
        far = p<1/16
        close = (hist>=1/6)&far
        groups,idx = np.unique(ids,return_inverse=True)
        events = np.repeat(idx.ravel(),mask.sum((1,2)))
        counts = np.bincount(events[close & truth],minlength=len(groups))
        r = dict(far=int(far.sum()),near_hist=int(close.sum()),hits=int(counts.sum()),
                 events=int((counts>0).sum()),top3=int(np.sort(counts)[-3:].sum()))
        for k,z in (("today",p),("history",hist),("union",five)):
            r[k] = metrics(z,p,truth,order)
        print(name,r["hits"],r["history"]["far_total"],r["near_hist"],r["events"],r["top3"],
              [(round(r[k]["ap"],6),r[k]["hits"],r[k]["far_hits"]) for k in ("today","history","union")],flush=True)
        rows[name] = r
    (CACHE/"history_probe.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
