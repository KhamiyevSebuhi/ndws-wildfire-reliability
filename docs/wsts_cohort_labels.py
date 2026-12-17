"""Compare sampling and label concentration. No model training."""
import numpy as np
from pathlib import Path
root = Path("runs/wsts_ensemble_dev")
files = [Path("runs/wsts_hybrid/oof.npz"),*sorted(root.glob("*/labels.npz"))]
seen = set()
print("split years events positive_events windows empty_windows eligible positives rate top5_share")
for file in files:
    with np.load(file) as a:
        ids,m,y = a["ids"],a["mask"],a["y"]
    assert not seen.intersection(ids)
    seen.update(ids)
    n = (m & (y==1)).sum((1,2))
    event = sorted([n[ids==e].sum() for e in np.unique(ids)], reverse=True)
    print(file.parent.name,sorted(set(k[:4] for k in ids)),len(event),np.count_nonzero(event),
          len(n),sum(n==0),m.sum(),n.sum(),round(n.sum()/m.sum(),7),round(sum(event[:5])/n.sum(),4))

with np.load(root/"validation/labels.npz") as a:
    ids,m,y = a["ids"],a["mask"],a["y"]
def mean_ap(model):
    results = []
    for g in range(2):
        score = np.load(root/f"validation/{g}_{model}.npy")[m]
        rank = np.argsort(-score)
        s = score[rank]
        ends = np.r_[s[1:]!=s[:-1],True]
        e = np.broadcast_to(ids[:,None,None],y.shape)[m][rank]
        p = y[m][rank]==1
        out = []
        for omit in ["none",*np.unique(ids)]:
            keep = e!=omit
            tp = np.cumsum(p&keep)[ends]
            n = np.cumsum(keep)[ends]
            out.append((np.diff(tp,prepend=0)*tp/np.maximum(n,1)).sum()/tp[-1])
        results.append(out)
    return np.mean(results,axis=0)
a,b = mean_ap("archive"), mean_ap("14.1")
for name,v,w in zip(["none",*np.unique(ids)],a,b):
    print("omit",name,((y==1)&m)[ids==name].sum(),round(v,6),round(w,6),round(w-v,6))
