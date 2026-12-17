"""H1. Frozen graph plus one fitted historical proximity coefficient."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit, logit
from .wsts_hybrid_oof import (OUT as OOF,SOURCE_SETS,EXPANSION_SET,load,prepare,
                               DEVICE,BandGraph,predict,event_folds)
from .wsts_robust_history import proximity
from .wsts_hybrid_eval import metrics,average_precision

OUT = Path("runs/wsts_h1_history")


def maps(x):
    current = x[:,0]>0
    stale = (x[:,2:6]>0).any(1) & ~current
    # Translate 32 pixels horizontally without wrapping. Alternate directions.
    shifted = np.zeros_like(stale)
    shifted[::2,:,32:] = stale[::2,:,:-32]
    shifted[1::2,:,:-32] = stale[1::2,:,32:]
    return dict(history=proximity(stale),shift=proximity(shifted & ~current),
                today=x[:,1],union=proximity(current | stale))


def logits(s):
    return logit(np.clip(s.astype(float),1e-12,1-1e-12))


def bce(z,t):
    return float(np.mean(np.where(t,20*np.logaddexp(0,-z),np.logaddexp(0,z))))


def fit(z,h,t):
    # Convex weighted BCE. Limit the logit change to two at distance one.
    a = 0.
    w = np.where(t,20.,1.)
    for _ in range(12):
        p = expit(z+a*h)
        grad = np.sum(w*h*(p-t.astype(float)))
        curvature = np.sum(w*h*h*p*(1-p))
        if curvature<1e-12:
            break
        nxt = float(np.clip(a-grad/curvature,-4.,4.))
        if abs(nxt-a)<1e-7:
            break
        a = nxt
    return a


def infer(root,loader):
    model = BandGraph().to(DEVICE)
    model.load_state_dict(torch.load(root/"best.pt",map_location="cpu",weights_only=True))
    return predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())


def adjusted(z,h,t):
    # Free calibration intercept has no effect on ranking at a fixed slope.
    b,a = 0.,0.
    w = np.where(t,20.,1.)
    for _ in range(18):
        p = expit(z+b+a*h)
        v = w*p*(1-p)
        g = w*(p-t)
        if v.sum()<1e-12:
            break
        mu = (v*h).sum()/v.sum()
        u = h-mu
        da = -(g*u).sum()/max((v*u*u).sum(),1e-12)
        da = float(np.clip(a+da,-4.,4.)-a)
        db = float(np.clip(-g.sum()/v.sum()-mu*da,-2,2))
        a += da
        b += db
        if max(abs(da),abs(db))<1e-6:
            break
    return b,a


def summary(pred,p,t):
    order = np.random.default_rng(42).permutation(len(p))
    return {k:metrics(s,p,t,order) for k,s in pred.items()}


def training():
    parts = [load(*spec) for spec in (*SOURCE_SETS,EXPANSION_SET)]
    data = tuple(np.concatenate(a) for a in zip(*parts))
    x,y,ids = data
    assert len(y)==566 and len(set(ids))==95
    return data


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    data = training()
    x,y,ids = data
    mask = prepare(data)[2]
    features = maps(x)
    with np.load(OOF/"oof.npz") as f:
        for key,arr in (("mask",mask),("ids",ids),("y",y),("proximity",x[:,1])):
            np.testing.assert_array_equal(f[key],arr)
        base,fold = f["scores"],f["fold"]
    report = {}
    pooled = {k:np.empty(y.shape) for k in ("base","history","shift","today","union","adjusted","adjusted_shift")}
    for i,held in enumerate(event_folds(ids)):
        root = OOF/f"fold_{i}"
        assert np.array_equal(held,fold==i)
        assert json.loads((root/"events.json").read_text())==dict(
            held=sorted(set(ids[held].tolist())),train=sorted(set(ids[~held].tolist())))
        loader,_,m = prepare(tuple(a[~held] for a in data))
        z = logits(infer(root,loader)[m])
        t = y[~held][m]==1
        a,b = mask & ~held[:,None,None],mask & held[:,None,None]
        assert np.array_equal(t,y[a]==1)
        zb,tb = logits(base[b]),y[b]==1
        pred = dict(base=zb,today=features["today"][b],union=features["union"][b])
        diag = dict(base=dict(train=bce(z,t),held=bce(zb,tb)))
        for key in ("history","shift"):
            h = features[key][a]
            alpha = fit(z,h,t)
            pred[key] = zb + alpha*features[key][b]
            diag[key] = dict(alpha=alpha,train=bce(z+alpha*h,t),held=bce(pred[key],tb))
            offset,slope = adjusted(z,h,t)
            label = "adjusted" if key=="history" else "adjusted_shift"
            pred[label] = zb + slope*features[key][b]
            diag[label] = dict(alpha=slope,offset=offset,train=bce(z+offset+slope*h,t),held=bce(pred[label]+offset,tb))
        for key,v in pred.items():
            pooled[key][b] = v
        row = summary(pred,features["today"][b],tb)
        report[str(i)] = dict(metrics=row,diagnostics=diag)
        print(i,diag,[(k,round(v["ap"],6)) for k,v in row.items()],flush=True)
        (OUT/"cv_extended.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    pred = {k:v[mask] for k,v in pooled.items()}
    t = y[mask]==1
    report["pooled"] = summary(pred,x[:,1][mask],t)
    report["mean"] = {k:float(np.mean([report[str(i)]["metrics"][k]["ap"] for i in range(3)])) for k in pred}
    names,g = np.unique(ids,return_inverse=True)
    event = np.repeat(g.ravel(),mask.sum((1,2)))
    largest = np.bincount(event[t]).argmax()
    keep = event!=largest
    report["drop_largest"] = dict(event=str(names[largest]),**{k:average_precision(pred[k][keep],t[keep]) for k in ("base","history","adjusted")})
    (OUT/"cv_extended.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report["mean"],report["drop_largest"],flush=True)


if __name__=="__main__":
    main()
