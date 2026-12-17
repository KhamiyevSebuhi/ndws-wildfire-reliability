"""Post-hoc sensitivity of frozen WSTS predictions. No fitting or threshold tuning."""
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt as edt

cache = Path("runs/wsts_ensemble_dev/2020")
with np.load(cache / "labels.npz") as a:
    y, ids, mask, far = (a[k] for k in ("y","ids","mask","far"))
pos = y == 1
near_old, full5, full15, repeat = np.zeros((4,*y.shape),bool)
observed = np.zeros(len(y),bool)
i = 0
files = sorted(Path("data/raw/wsts_independent_2020").glob("2020_fire_*.npz"))
assert len(files) == 106
for path in files:
    with np.load(path) as rec:
        f = rec["fire"]
        assert len(f)==14 and np.all(np.diff(rec["dates"].astype("datetime64[D]"))==np.timedelta64(1,"D"))
        assert np.array_equal(rec["hhmm"][4:-1]>0, f[4:-1])
    for t in range(4,13):
        if not f[t].any():
            continue
        r,c = (int(np.clip(np.median(v)-64,0,n-128)) for v,n in zip(np.nonzero(f[t]),f.shape[1:]))
        sl = np.s_[r:r+128,c:c+128]
        now = f[t][sl]
        if not now.any():
            continue
        old = f[t-4:t].any(0)
        d = edt(~now)
        assert ids[i] == path.stem
        assert np.array_equal(y[i], np.where(now,-1,f[t+1][sl].astype(np.int8)))
        assert np.array_equal(mask[i], (d>5)&~old[sl])
        assert np.array_equal(far[i], d>15)
        full = edt(~f[t])[sl]
        full5[i],full15[i] = full>5,full>15
        if old.any():
            near_old[i] = edt(~old)[sl]<=1
        if t<12:
            observed[i] = True
            if f[t+2].any():
                repeat[i] = edt(~f[t+2])[sl]<=1
        i += 1
assert i == len(y) == 626
positive = mask & pos
counts = positive.sum((1,2))
events = sorted((counts[ids==e].sum(),e) for e in np.unique(ids))[::-1]
print("events, positive events, zero-positive windows",len(events),sum(v>0 for v,e in events),sum(counts==0))
print("top 5,10 positive counts",*[sum(v for v,e in events[:n]) for n in (5,10)])
for name,m in [("primary",mask),("near_old",mask&near_old),("far",mask&far),("far_near_old",mask&far&near_old)]:
    test = m & pos & observed[:,None,None]
    print(name,"t+2 within 1px", (test&repeat).sum(),"of",test.sum())

def ap(s,t):
    thresholds,freq = np.unique(-s[t],return_counts=True)
    ranks = np.searchsorted(np.sort(-s),thresholds,side="right")
    return (freq*np.cumsum(freq)/ranks).sum()/freq.sum()

models = ("archive","14.1","13.3","14.4")
scores = [[np.load(cache/f"{g}_{model}.npy",mmap_mode="r") for g in range(2)] for model in models]
print("region pixels positives prevalence",*models)
for name,m in [("primary",mask),("full5",mask&full5),("5to15",mask&~far),
               ("over15",mask&far),("full15",mask&far&full15),
               ("old1",mask&near_old),("no_old1",mask&~near_old),
               ("no_old1_full5",mask&~near_old&full5),("no_old1_full15",mask&~near_old&far&full15)]:
    t = pos[m]
    results = [np.mean([ap(s[m],t) for s in pair]) for pair in scores]
    if name=="primary":
        np.testing.assert_allclose(results,[.029912,.031427,.028351,.028278],atol=6e-7)
    print(name,len(t),t.sum(),*(f"{v:.7f}" for v in [t.mean(),*results]),flush=True)
for n in (5,10):
    m = mask & ~np.isin(ids,[e for v,e in events[:n]])[:,None,None]
    t = pos[m]
    print("exclude_top",n,len(t),t.sum(),*[round(float(np.mean([ap(s[m],t) for s in pair])),7) for pair in scores])
