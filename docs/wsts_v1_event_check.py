"""Leave one event out of the six-seed fresh comparison without refitting."""
import json
import numpy as np
from .wsts_v1_replication_eval import load, FRESH, OUT, verify, far_mask, past_fire, score, resample, SEEDS, EXTRA


def main():
    data = load(FRESH,(2022,),len(verify()["sample"]),FRESH)
    x,y,events = data
    mask = far_mask(data) & ~past_fire(data)
    groups,ids = np.unique(events,return_inverse=True)
    draws = np.ones((len(groups)+1,len(groups)))
    draws[1:] -= np.eye(len(groups))
    hour = x[:,9].copy()
    ap = {}
    for mode in ("base","graph"):
        x[:,9] = hour if mode=="graph" else 0
        ap[mode] = np.mean([resample(score(data,seed,mode),y,mask,ids,draws)
                            for seed in (*SEEDS,*EXTRA)],axis=0)
    delta = ap["graph"]-ap["base"]
    reference = json.loads((OUT/"fresh.json").read_text())["splits"]["2022_fresh"]
    np.testing.assert_allclose(delta[0],reference["combined"]["delta"])
    rows = [dict(event=str(g),positives=int(((y==1)&mask)[ids==i].sum()),
                 delta_without_event=float(delta[i+1])) for i,g in enumerate(groups)]
    print(sorted(rows,key=lambda r:-r["positives"])[:3],(delta[1:]>0).sum(),delta[1:].min(),delta[1:].max())
    (OUT/"leave_one_out.json").write_text(json.dumps(rows,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
