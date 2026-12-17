"""Paired tile resampling on validation holdout. Ties use step average precision."""
import json
import numpy as np
from .ndws_32952_compare import load_split,OUT,BASE,MIX,read,PREV_FIRE_IDX,fire_distances

def bootstrap(scores,mask,truth,draws):
    thresholds=np.unique(-scores[mask & truth])
    positive=np.zeros((len(scores),len(thresholds)))
    total=np.zeros_like(positive)
    for i,(s,m,t) in enumerate(zip(scores,mask,truth)):
        total[i]=np.searchsorted(np.sort(-s[m]),thresholds,side="right")
        positive[i]=np.searchsorted(np.sort(-s[m&t]),thresholds,side="right")
    count=np.diff(positive,axis=1,prepend=0)
    result=np.zeros(len(draws))
    for start in range(0,len(thresholds),512):
        sl=slice(start,start+512)
        result+=((draws@count[:,sl])*(draws@positive[:,sl])/np.maximum(1,draws@total[:,sl])).sum(1)
    return result/(draws@positive[:,-1])

if __name__=="__main__":
    x,y=load_split("val","data/processed")
    hold=np.array(read(BASE/"metrics.json")["holdout_tiles"])
    prev=x[hold,PREV_FIRE_IDX]
    truth=y[hold]==1
    new=(prev==0)&(y[hold]!=-1)
    far=new&(fire_distances(prev)>5)
    data=read(OUT/"comparison.json")
    runs={"NDWS":BASE,"Mixed":MIX,"NDWS_fine":OUT/"control_fine","Fine":OUT/"fine"}
    n=len(hold)
    draws=np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    results={}
    for metric,mask in [("new",new),("far",far),("all",y[hold]!=-1)]:
        estimates={}
        for name,path in runs.items():
            s=np.load(path/"selected_by_ap_new"/"val_pred.npy",mmap_mode="r")[hold]
            est=bootstrap(s,mask,truth,draws)
            np.testing.assert_allclose(data[name]["AP-new"][metric]["ap"],est[0],atol=1e-8)
            estimates[name]=est
        results[metric]={}
        for a,b in [("Mixed","NDWS"),("Fine","Mixed"),("Fine","NDWS_fine"),("Fine","NDWS")]:
            diff=estimates[a]-estimates[b]
            results[metric][a+"-"+b]=[float(diff[0]),*np.percentile(diff[1:],[2.5,97.5]).tolist()]
        print(metric,results[metric],flush=True)
    (OUT/"intervals.json").write_text(json.dumps(results,indent=2))
