"""H1 paired ensembles and exploratory intercept diagnostic on reused cohorts."""
import json
import numpy as np

from .wsts_h1_history import training,prepare,proximity,infer,fit,logits,OUT,summary,adjusted
from .wsts_robust_probe import folder,NEW,SEEDS,CACHE,REPL,load,NEW_2023,DATA_2023,DATA_2022,DATA_2016,DATA,WIND


def unpack(data):
    loader,y,m = prepare(data)
    x = data[0]
    h = proximity((x[:,2:6]>0).any(1)&(x[:,0]==0))[m]
    return loader,m,y[m]==1,x[:,1][m],h


def ensemble(loader,m,seeds):
    s = np.zeros(int(m.sum()))
    for seed in seeds:
        s += infer(folder("bands",seed),loader)[m]
    return logits(s/len(seeds))


def main():
    loader,m,t,p,h = unpack(training())
    report = {"fits":[]}
    for seeds in (SEEDS,NEW):
        z = ensemble(loader,m,seeds)
        a = fit(z,h,t)
        b,c = adjusted(z,h,t)
        report["fits"].append(dict(original=a,intercept=b,adjusted=c))
        print(seeds,a,b,c,flush=True)
    refs = [json.loads((d/"evaluation.json").read_text()) for d in (CACHE,REPL)]
    for name,(path,wind,year) in {"2023_remaining":(NEW_2023,NEW_2023,2023),
            "validation":(DATA,WIND,2018),"2023_original":(DATA_2023,DATA_2023,2023),
            "2022":(DATA_2022,WIND,2022),"2016":(DATA_2016,DATA_2016,2016)}.items():
        n = 12 if name=="validation" else len(list(path.glob(f"{year}_fire_*.npz")))
        loader,m,t,p,h = unpack(load(path,(year,),n,wind))
        report[name] = []
        for i,seeds in enumerate((SEEDS,NEW)):
            z = ensemble(loader,m,seeds)
            params = report["fits"][i]
            r = summary(dict(base=z,history=z+params["original"]*h,adjusted=z+params["adjusted"]*h),p,t)
            np.testing.assert_allclose(r["base"]["ap"],refs[i][name]["bands" if i else "566"]["ap"],atol=1e-8)
            print(name,i,[(round(v["ap"],6),v["far_hits"]) for v in r.values()],flush=True)
            report[name].append(r)
        (OUT/"evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
