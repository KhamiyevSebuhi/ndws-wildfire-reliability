"""Post-hoc sensitivity to concentrated historical detections, not a new test."""
import json
import numpy as np
import torch
from .wsts_ssl_replicate_eval import BandGraph,DEVICE,load,prepare,predict,folder,NEW_2023,SEEDS,NEW,CACHE
from .wsts_robust_history import proximity
from src.metrics import average_precision

def main():
    data = load(NEW_2023,(2023,),len(list(NEW_2023.glob("2023_fire_*.npz"))),NEW_2023)
    x,_,ids = data
    loader,y,mask = prepare(data)
    hist = (x[:,2:6]>0).any(1)
    truth = y[mask]==1
    names,g = np.unique(ids,return_inverse=True)
    event = np.repeat(g.ravel(),mask.sum((1,2)))
    close = (proximity(hist)[mask]>=1/6)&(x[:,1][mask]<1/16)
    counts = np.bincount(event[close & truth],minlength=len(names))
    top = counts.argsort()[::-1][:3]
    assert counts[top].sum()==175
    scores = {"history":proximity(hist)[mask],"union":proximity(hist | (x[:,0]>0))[mask]}
    model = BandGraph().to(DEVICE)
    for seeds in (SEEDS,NEW):
        z = np.zeros(len(event))
        for seed in seeds:
            model.load_state_dict(torch.load(folder("bands",seed)/"best.pt",map_location="cpu",weights_only=True))
            z += predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())[mask]
        scores[str(seeds[0])] = z/len(seeds)
    rows = {}
    for drop in ([],*[ [i] for i in top ],top):
        keep = ~np.isin(event,drop)
        r = {k:average_precision(s[keep],truth[keep]) for k,s in scores.items()}
        r["positives"] = int(truth[keep].sum())
        rows[",".join(names[drop]) or "full"] = r
        print(list(rows)[-1],r,flush=True)
    (CACHE/"sensitivity.json").write_text(json.dumps(rows,indent=2))

if __name__=="__main__":
    main()
