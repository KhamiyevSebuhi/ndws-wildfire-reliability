"""Phase 8 only. Paths for previous campaigns are read-only inputs."""
from pathlib import Path
import os,json,csv,hashlib,io
import numpy as np
from tools.phase7_feature_ablation.common import split,read,rows,digest,ROOT,DATA
from tools.phase7_feature_ablation.score import rank,metrics,strata
R=Path('results/phase8_multistream')
RUN=Path('runs/phase8_multistream')
D=Path('docs/phase8_multistream')
FIG=Path('report/figures/phase8_multistream')
A=ROOT.parent/'ndws-astra'
OLD=A/'runs/astra_phase7'
RESULT=A/'results/astra_phase7'
def atomic(p,write,replace=False):
    if p.exists() and not replace:
        raise FileExistsError(p)
    tmp=p.with_name(p.name+'.part')
    with tmp.open('wb') as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)
def save(p,obj,replace=False):
    atomic(p,lambda f:f.write(json.dumps(obj,indent=1,allow_nan=False,default=lambda a:a.item()).encode()),replace)
def table(p,records,replace=False):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,list(dict.fromkeys(k for item in records for k in item)))
    writer.writeheader()
    writer.writerows(records)
    atomic(p,lambda f:f.write(stream.getvalue().encode()),replace)
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def masks(x,y):
    s=strata(x,y)
    return {k:s[k] for k in ['small','large','near','far','existing','unknown','windy','sparse','front']}
def alert(p,y):
    valid=y!=-1
    v=p[valid]; n=int(.01*len(v))
    cut=np.partition(v,-n)[-n]
    a=(p>cut)&valid
    tie=(p==cut)&valid
    a.ravel()[np.flatnonzero(tie)[:n-a.sum()]]=True
    return a
def average(pred,kind):
    if kind=='prob':return np.mean(pred,axis=0)
    v=np.zeros_like(pred[0])
    for p in pred:
        q=np.clip(p,1e-7,1-1e-7)
        v+=np.log(q)-np.log1p(-q)
    return 1/(1+np.exp(-v/len(pred)))
def overlap(a,b,y,scope):
    out=[]
    for k,v in scope.items():
        mask=(y==1)&(v[:,None,None] if v.ndim==1 else v)
        hit=a[mask];other=b[mask]
        out.append(dict(stratum=k,n=len(hit),both=int((hit&other).sum()),only_a=int((hit&~other).sum()),only_b=int((other&~hit).sum()),neither=int((~hit&~other).sum())))
    return out

