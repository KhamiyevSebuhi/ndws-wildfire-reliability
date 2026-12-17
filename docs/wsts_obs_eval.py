"""Compare Q1 with matched H5 standard and archive using frozen validation checkpoints."""
import sys
from .wsts_obs_proxy import OUT, h, data, load, Obs, CASES, paired_ap, np, torch, json, Path
from .wsts_h7_eval import ap, predict, stats, folder, DEVICE
from torch.utils.data import DataLoader,TensorDataset

def infer(x,y,key,root,model):
    model.load_state_dict(torch.load(root/"best.pt",map_location="cpu",weights_only=True))
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=8)
    return predict(model.to(DEVICE),loader,DEVICE,torch.cuda.is_bf16_supported())

def evaluate(cv):
    if cv:
        d,_=data()
    else:
        path,wind,year=CASES["2023_remaining"]
        d=load(path,(year,),44,wind)
    x,y,ids=d
    mask=h.prepare(d)[2]
    far=x[:,1]<1/16
    if not cv:
        with np.load("runs/wsts_ensemble_dev/2023_remaining/labels.npz") as a:
            for k,v in zip(("mask","y","ids"),(mask,y,ids)):
                np.testing.assert_array_equal(a[k],v)
    report={}
    scores={k:np.zeros(y.shape,np.float64) for k in ["standard","Q1","archive"]}
    jobs=list(enumerate(h.event_folds(ids))) if cv else [(s,slice(None)) for s in (42,43,44)]
    for i,ix in jobs:
        key=f"fold_{i}" if cv else f"seed_{i}"
        archive=h.OOF/key if cv else folder("bands",i)
        for k,root in [("standard",h.STANDARD/key),("Q1",OUT/key),("archive",archive)]:
            s=infer(x[ix] if k=="Q1" else x[ix,:10],y[ix],key,root,Obs() if k=="Q1" else h.BandGraph())
            scores[k][ix]+=s
            m=stats({k:s},y[ix],mask[ix],far[ix])[k]
            if k!="archive":
                r=json.loads((root/"complete.json").read_text())
                m.update(selected=r["selected"],warning=r["warning"],curve=r["curve"])
            report.setdefault(key,{})[k]=m
            print(key,k,m["ap"],m["far_ap"],m.get("warning"),flush=True)
    if not cv:
        for s in scores.values():
            s/=3
        np.testing.assert_allclose(scores["archive"][mask],np.load("runs/wsts_ensemble_dev/2023_remaining/0_archive.npy")[mask],atol=1e-7)
    combined=stats(scores,y,mask,far)
    print(combined,flush=True)
    report["pooled"]=combined
    gaps=x[:,10:].any(axis=1)
    subsets={}
    for name,region in [("gap",mask&gaps),("clear_proxy",mask&~gaps)]:
        t=y[region]==1
        subsets[name]=dict(pixels=len(t),positive=int(t.sum()),ap={k:ap(s[region],t) for k,s in scores.items()})
    print(subsets,flush=True)
    report["mean"]={k:np.mean([report[j][k]["ap"] for j in report if j!="pooled"]) for k in scores}
    report["subsets"]=subsets
    names,idx=np.unique(ids,return_inverse=True)
    n=len(names)
    draws=np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    boot={k:paired_ap(s,y,mask,idx.ravel(),draws) for k,s in scores.items()}
    for k,s in boot.items():
        np.testing.assert_allclose(s[0],combined[k]["ap"])
        report["vs_"+k]=np.nanpercentile(boot["Q1"]-s,[2.5,97.5]).tolist()
    print(report["mean"],report["vs_standard"],report["vs_archive"])
    (OUT/("cv.json" if cv else "additional.json")).write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":
    evaluate(sys.argv[1]=="cv")
