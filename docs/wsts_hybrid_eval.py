"""Fit only to held-event predictions and lock choices on 2018 before evaluation."""
import json
import numpy as np
import torch
from .wsts_hybrid_oof import OUT, BandGraph
from .wsts_graph_replication import folder
from .wsts_v1_regularization_eval import (DEVICE, load, DATA, WIND, prepare, average_precision,
    DATA_2016,DATA_2022,DATA_2023,NEW_2023,predict,resample)
from .final_benchmark import top_one_percent
from src.hybrid_rank import GRID,weighted,fit_heads,predict_head


def pack(s,p,y,mask):
    return s[mask].astype(float),p[mask].astype(float),y[mask]==1


def choose(s,p,y):
    grid = {w:average_precision(weighted(s,p,w),y) for w in GRID}
    return max(grid,key=grid.get),grid


def metrics(z,p,y,order):
    ix = top_one_percent(z,order)
    over = p<1/16
    return dict(near_ap=average_precision(z[~over],y[~over]),
                far_ap=average_precision(z[over],y[over]),
                ap=average_precision(z,y),hits=int(y[ix].sum()),alerts=len(ix),
                positives=int(y.sum()),far_hits=int((y[ix]&over[ix]).sum()),
                far_total=int((y&over).sum()),far_alerts=int(over[ix].sum()))


def methods(s,p,w,params):
    yield "bands",s
    yield "distance",p
    yield "weighted",weighted(s,p,w)
    if w==0:
        yield "fixed25",weighted(s,p,.25)
    yield "learned",predict_head(s,p,params)
    yield "experts",predict_head(s,p,params,True)


def fit():
    with np.load(OUT/"oof.npz") as d:
        s,p,y,mask,ids,fold = [d[k] for k in ("scores","proximity","y","mask","ids","fold")]
    diagnostics = []
    for i in range(3):
        # Both halves excluded from this fold's neural fit, even indirectly.
        events = np.random.default_rng(42).permutation(np.unique(ids[fold==i]))
        half = np.isin(ids,events[::2])
        for side in [half,~half]:
            train = mask & ((fold==i)&side)[:,None,None]
            held = mask & ((fold==i)&~side)[:,None,None]
            a,b,c = pack(s,p,y,train)
            params = fit_heads(a,b,c)
            w,_ = choose(a,b,c)
            report = dict(fold=i,weight=w)
            for key,m in (("fit",train),("held",held)):
                u,v,t = pack(s,p,y,m)
                report[key] = {k:average_precision(z,t) for k,z in methods(u,v,w,params)}
            diagnostics.append(report)
    params = fit_heads(*pack(s,p,y,mask))
    (OUT/"heads.json").write_text(json.dumps(dict(params=params,checks=diagnostics),indent=2,allow_nan=False))
    print("OOF heads",params,flush=True)
    return params


def main():
    params = fit()
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    model = BandGraph().to(DEVICE)
    results = {}
    for name,(directory,wind,year) in cases.items():
        n = 12 if name=="validation" else len(list(directory.glob(f"{year}_fire_*.npz")))
        data = load(directory,(year,),n,wind)
        loader,y,mask = prepare(data)
        order = np.random.default_rng(42).permutation(int(mask.sum()))
        groups,ids = np.unique(data[2],return_inverse=True)
        ng = len(groups)
        draws = np.vstack([np.ones(ng),np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
        results[name] = {}
        for group,seeds in (("original",range(42,45)),("replication",range(45,48))):
            scores = np.zeros(y.shape,dtype=float)
            for seed in seeds:
                path = folder("bands",seed)/"best.pt"
                model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                scores += predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
            s,p,t = pack(scores/len(seeds),data[0][:,1],y,mask)
            if name=="validation" and group=="original":
                w,grid = choose(s,p,t)
                (OUT/"selection.json").write_text(json.dumps(dict(weight=w,grid=grid),indent=2))
                print("Validation grid",grid,flush=True)
            row = {}
            for k,z in methods(s,p,w,params):
                r = metrics(z,p,t,order)
                if name=="2023_remaining":
                    assert len(y)==191 and r["positives"]==877
                    full = np.zeros(y.shape,dtype=float)
                    full[mask] = z
                    b = resample(full,y,mask,ids,draws)
                    np.testing.assert_allclose(b[0],r["ap"])
                    if k=="bands":
                        base = b[1:]
                    else:
                        r["ci95"] = np.nanpercentile(b[1:]-base,[2.5,97.5]).tolist()
                row[k] = r
            prior = json.loads((folder("bands",45).parents[1]/"evaluation.json").read_text())
            ref = prior[name]["old" if group=="original" else "new"]["bands"]
            np.testing.assert_allclose(row["bands"]["ap"],ref["ap"],atol=1e-8)
            results[name][group] = row
            print(name,group,{k:round(m["ap"],6) for k,m in row.items()},flush=True)
        (OUT/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
