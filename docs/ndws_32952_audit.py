"""Verify the provided fire masks and the untouched NDWS validation files, without loading test."""
import hashlib,json
from pathlib import Path
import numpy as np
base=Path("data/processed")
mixed=Path("data/ndws_firecomp_32952")
out=Path("runs/ndws_32952_audit")
out.mkdir(exist_ok=True)
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def pairs(x,y):
    return [hashlib.sha256(a.astype("i1").tobytes()+b.astype("i1").tobytes()).digest() for a,b in zip(x,y)]
def load(folder,file):
    return np.load(folder/(file+".npy"),mmap_mode="r")
meta=json.loads((mixed/"meta.json").read_text())
for file in ("stats.json","val_x.npy","val_y.npy"):
    assert sha(base/file)==sha(mixed/file)
p=Path("firecomp_ndws_masks_32952.npz")
assert sha(p)==meta["firecomp_archive_sha256"]
x,y=load(mixed,"train_x"),load(mixed,"train_y")
assert len(y)==len(x)==32952
for file,all_data in [("train_x",x),("train_y",y)]:
    original=load(base,file)
    for i in range(0,14979,128):
        batch=original[i:i+128]
        assert np.array_equal(batch,all_data[i:i+len(batch)],equal_nan=True)
idx=meta["channels"].index("PrevFireMask")
with np.load(p,allow_pickle=False) as a:
    print(a.files)
    c,t=a["current"],a["target"]
    assert np.array_equal(x[14979:,idx],c) and np.array_equal(y[14979:],t)
    print("fire IDs",len(np.unique(a["fire_id"])) if "fire_id" in a else "not included")
    print("fields",[(k,str(a[k].dtype),a[k].shape) for k in a.files])
nd=pairs(x[:14979,idx],y[:14979])
val=pairs(load(base,"val_x")[:,idx],load(base,"val_y"))
fire=pairs(c,t)
report={"sha256":sha(p),"train":len(y),"ndws":len(nd),"val":len(val),"firecomp":len(fire),
        "firecomp_mask_pair_unique":len(set(fire)),"fc_rows_matching_val_pair":sum(k in set_val for set_val in [set(val)] for k in fire),
        "fc_pairs_matching_nd_train":len(set(fire)&set(nd)),"nd_pairs_matching_val":len(set(nd)&set(val))}
for tag,cur,tgt in [("ndws",x[:14979,idx],y[:14979]),("firecomp",c,t),("val",load(base,"val_x")[:,idx],load(base,"val_y"))]:
    new=(cur==0)&(tgt!=-1)
    pos=new&(tgt==1)
    report[tag+"_summary"]=dict(positive_new=int(pos.sum()),eligible=int(new.sum()),unknown=float((tgt==-1).mean()),
        empty_current=int((~(cur==1).any((1,2))).sum()),empty_new=int((~pos.any((1,2))).sum()))
print(report)
(out/"data.json").write_text(json.dumps(report,indent=2))
