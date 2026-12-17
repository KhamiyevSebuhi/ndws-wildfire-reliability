"""Fixed spatial decay control inspired by event point processes. No fitting."""
import json
import numpy as np
from scipy.signal import fftconvolve
from .wsts_robust_history import load,prepare,metrics,CACHE,DATA,WIND,NEW_2023,DATA_2023,DATA_2022,DATA_2016


def density(x,history):
    h,w = x.shape[-2:]
    r,c = np.ogrid[1-h:h,1-w:w]
    kernel = (1+(r*r+c*c)/25.)**(-1.5)
    a = x[:,0].astype(float)
    if history:
        for d in range(1,5):
            a += x[:,6-d]*2.**(-d)
    return np.stack([fftconvolve(tile,kernel,mode="same") for tile in a]).round(10)


def main():
    rows = {}
    for name,(path,wind,year) in {"2023_remaining":(NEW_2023,NEW_2023,2023),
            "validation":(DATA,WIND,2018),"2023_original":(DATA_2023,DATA_2023,2023),
            "2022":(DATA_2022,WIND,2022),"2016":(DATA_2016,DATA_2016,2016)}.items():
        n = 12 if name=="validation" else len(list(path.glob(f"{year}_fire_*.npz")))
        data = load(path,(year,),n,wind)
        _,y,mask = prepare(data)
        p = data[0][:,1][mask]
        order = np.random.default_rng(42).permutation(len(p))
        rows[name] = {k:metrics(density(data[0],flag)[mask],p,y[mask]==1,order)
                      for k,flag in (("current",False),("five",True))}
        print(name,[(k,round(v["ap"],6),v["far_hits"]) for k,v in rows[name].items()],flush=True)
    (CACHE/"density_probe.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
