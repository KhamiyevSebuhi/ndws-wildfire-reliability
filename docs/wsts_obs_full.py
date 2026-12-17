"""Matched full fits for pre-existing additional 2023 cohort."""
from .wsts_obs_proxy import data,h,OUT,replace,json,Obs
if __name__=="__main__":
    d,v=data()
    tr,val=h.prepare(d),h.prepare(v)
    for seed in (42,43,44):
        key=f"seed_{seed}"
        dest=OUT/key
        marker=dest/"complete.json"
        if marker.exists():
            continue
        cfg=replace(h.RECIPES["dropout"],steps=680,interval=170,patience=4)
        row=h.fit(tr,val,seed,cfg,dest,factory=Obs)
        row["warning"]=h.divergence(row)
        marker.write_text(json.dumps(row,indent=2))
