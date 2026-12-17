"""Frozen NDWS predictor. No fitting, threshold tuning or automatic test evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from src.data import load_split, fire_distances, PREV_FIRE_IDX
from src.metrics import compute_metrics
from src.evaluate_spread import top_one_percent

HERE=Path(__file__).resolve().parent

def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(2**20),b""):
            h.update(block)
    return h.hexdigest()

def regions(x,y):
    prev=x[:,PREV_FIRE_IDX]
    d=fire_distances(prev)
    new=(prev==0)&(y!=-1)
    return dict(all=y!=-1,new=new,far=new&(d>5)&np.isfinite(d))

def metrics(s,y,masks,thresholds):
    result={}
    for k,mask in masks.items():
        m=compute_metrics(s,y,valid=mask,threshold=thresholds[k])
        scores=s[mask]
        pos=y[mask]==1
        if not len(scores) or not pos.any():
            raise ValueError(f"No positive pixels in {k}")
        idx=top_one_percent(scores,np.random.default_rng(42).permutation(len(scores)))
        m.update(top1_hits=int(pos[idx].sum()),top1_alerts=len(idx),
                 top1_precision=float(pos[idx].mean()),top1_recall=float(pos[idx].sum()/pos.sum()))
        result[k]=m
    return result

def predict(data,split,manifest,device):
    import torch
    from src.data import NDWSDataset
    from src.models.unet import UNET
    from torch.utils.data import DataLoader
    device=torch.device(device if device!="auto" else "cuda" if torch.cuda.is_available() else "cpu")
    if device.type=="cpu":
        torch.set_num_threads(min(6,torch.get_num_threads()))
    use_amp=device.type=="cuda" and torch.cuda.is_bf16_supported()
    print("Inference",device,"bf16",use_amp)
    ds=NDWSDataset(split,data_dir=data,fire_feature_mode="distance")
    nets=[]
    for item in manifest["members"]:
        dual=manifest["dual"]
        model=UNET(in_channels=13,features=manifest["features"],auxiliary_count=True,
                   weather_indices=tuple(range(11)) if dual else None,
                   fusion_attention=dual,spatial_dropout=manifest["dropout"])
        model.load_state_dict(torch.load(HERE/item["weights"],map_location="cpu",weights_only=True))
        nets.append(model.to(device).eval())
    out=[]
    with torch.inference_mode(),torch.autocast(device.type,dtype=torch.bfloat16,enabled=use_amp):
        for x,*_ in DataLoader(ds,batch_size=16,shuffle=False):
            x=x.to(device)
            scores=[model(x).float().sigmoid()[:,0].cpu().numpy() for model in nets]
            out.append(np.mean(scores,axis=0))
    return np.concatenate(out)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--mode",choices=["holdout","validation","test"],default="holdout")
    ap.add_argument("--infer",action="store_true",help="Regenerate scores from weights")
    ap.add_argument("--device",default="auto")
    ap.add_argument("--out",type=Path,default=HERE/"output")
    a=ap.parse_args()
    for line in (HERE/"SHA256SUMS").read_text().splitlines():
        sha,name=line.split("  ",1)
        if digest(HERE/name)!=sha:
            raise ValueError("Package checksum mismatch: "+name)
    manifest=json.loads((HERE/"manifest.json").read_text())
    split="test" if a.mode=="test" else "val"
    if split=="val":
        for name,sha in manifest["validation_sha256"].items():
            if digest(a.data/name)!=sha:
                raise ValueError("Validation data/order mismatch: "+name)
    if a.infer or split=="test":
        if json.loads((a.data/"stats.json").read_text())!=json.loads((HERE/"stats.json").read_text()):
            raise ValueError("Normalization stats mismatch")
        scores=predict(a.data,split,manifest,a.device)
        if split=="val":
            print("Max absolute score difference",np.abs(scores-np.load(HERE/"val_pred.npy")).max())
    else:
        scores=np.load(HERE/"val_pred.npy")
    x,y=load_split(split,a.data)
    if scores.shape!=y.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid predictions")
    if a.mode=="holdout":
        ix=np.array(manifest["holdout_tiles"])
        x,y,scores=x[ix],y[ix],scores[ix]
    thresholds=manifest["thresholds"]["benchmark" if split=="test" else "selection"]
    report=metrics(scores,y,regions(x,y),thresholds)
    if a.mode=="holdout" and not a.infer:
        ref=json.loads((HERE/"expected.json").read_text())["holdout"]
        for k in report:
            for key,value in report[k].items():
                np.testing.assert_allclose(value,ref[k][key],rtol=1e-7,atol=1e-9)
        print("Reference check passed")
    a.out.mkdir(exist_ok=True,parents=True)
    prefix=a.mode+("_infer" if a.infer or split=="test" else "_cached")
    np.save(a.out/(prefix+".npy"),scores)
    (a.out/(prefix+".json")).write_text(json.dumps(report,allow_nan=False,indent=2))
    print(a.mode,len(y),"tiles")
    for k,m in report.items():
        print(k," ".join(f"{key}={m[key]:.5f}" for key in ("auc_pr","precision","recall","f1","iou")))

if __name__=="__main__":
    main()
