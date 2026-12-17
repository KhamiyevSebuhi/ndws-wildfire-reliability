"""Fixed NDWS comparison. No test arrays. Selection rule and tie order follow the project."""
import json
from pathlib import Path
import numpy as np
import yaml
from src.data import load_split, fire_distances
from src.constants import PREV_FIRE_IDX
from src.metrics import average_precision
from src.evaluate_spread import top_one_percent

OUT=Path("runs/ndws_32952_audit")
BASE=Path("runs/unet_focal_distance_aux_count")
MIX=Path("runs/unet_ndws_firecomp_32952_20261217_212014_943")
def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def measure(scores,labels,previous,distances):
    valid=labels!=-1
    new=valid&(previous==0)
    far=new&(distances>5)&np.isfinite(distances)
    r={}
    for key,mask in [("all",valid),("new",new),("far",far)]:
        s=scores[mask]
        t=labels[mask]==1
        order=np.random.default_rng(42).permutation(len(s))
        ix=top_one_percent(s,order)
        r[key]=dict(ap=float(average_precision(s,t)),positive=int(t.sum()),
           alerts=len(ix),hits=int(t[ix].sum()),recall=float(t[ix].sum()/t.sum()),
           precision=float(t[ix].mean()))
        if key=="new":
            r[key]["far_hits"]=int((t[ix]&far[mask][ix]).sum())
    return r

def run():
    x,y=load_split("val","data/processed")
    prev=x[:,PREV_FIRE_IDX]
    dist=fire_distances(prev)
    assert len(y)==1877
    hold=np.sort(np.random.default_rng(2026).permutation(len(y))[:625])
    base_cfg=yaml.safe_load((BASE/"config.yaml").read_text())
    result={}
    runs={"NDWS":BASE,"Mixed":MIX}
    if (OUT/"control_fine"/"metrics.json").is_file():
        runs["NDWS_fine"]=OUT/"control_fine"
    fine=OUT/"fine"
    if (fine/"metrics.json").is_file():
        runs["Fine"]=fine
    for name,p in runs.items():
        cfg=yaml.safe_load((p/"config.yaml").read_text())
        if name=="Mixed":
            for k,v in base_cfg.items():
                if k not in ("data_dir","run_dir"):
                    assert cfg[k]==v,k
        meta=read(p/"metrics.json")
        assert np.array_equal(hold,meta["holdout_tiles"])
        history=meta["history"]
        best=meta["best_new_epoch"]
        result[name]={"selection_epoch":best,"all_epoch":meta["best_epoch"],"epochs":len(history)}
        for tag,i in (("chosen",best-1),("last",-1)):
            t=history[i]
            result[name][tag]=dict(train=t["train_loss"],val=t["val"]["loss"],selection_new=t["val"]["selection_ap_new"])
        for rule,folder in (("AP-new",p/"selected_by_ap_new"),("AP-all",p)):
            s=np.load(folder/"val_pred.npy",mmap_mode="r")
            r=measure(s[hold],y[hold],prev[hold],dist[hold])
            key="selected_by_ap_new" if rule=="AP-new" else "selected_by_ap_all"
            np.testing.assert_allclose(r["new"]["ap"],meta["holdout_ap_new"][key],atol=1e-7)
            result[name][rule]=r
            if rule=="AP-new":
                result[name]["full"]=measure(s,y,prev,dist)
        print(name,result[name],flush=True)
    budget=read(OUT/"budget.json")
    scores=OUT/"budget_val.npy"
    if budget["selected"]==result["Mixed"]["selection_epoch"]:
        budget["holdout"]=result["Mixed"]["AP-new"]
    else:
        if not scores.exists():
            import torch
            from src.models.unet import UNET
            from src.train import make_loaders
            cfg=yaml.safe_load((MIX/"config.yaml").read_text())
            cfg["num_workers"]=0
            m=UNET(in_channels=13,features=cfg["features"],auxiliary_count=True)
            m.load_state_dict(torch.load(OUT/"budget_apnew.pt",map_location="cpu",weights_only=True))
            m.cuda().eval()
            loader=make_loaders(cfg,list(range(12)),torch.device("cuda"),budget["selected"])["val"]
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                s=np.concatenate([m(b[0].cuda()).float().sigmoid()[:,0].cpu().numpy() for b in loader])
            np.save(scores,s)
        budget["holdout"]=measure(np.load(scores)[hold],y[hold],prev[hold],dist[hold])
    result["budget"]=budget
    (OUT/"comparison.json").write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=="__main__":
    run()
