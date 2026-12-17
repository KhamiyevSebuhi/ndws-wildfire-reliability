"""Diagnostic only. Allocate the same distant budget globally or by event size."""
import json
import numpy as np
import torch
from .wsts_ssl_replicate_eval import (BandGraph,DEVICE,load,prepare,predict,folder,
    NEW_2023,SEEDS,NEW,CACHE,OUT)


def allocate(event,budget):
    counts = np.bincount(event)
    raw = counts*budget/len(event)
    q = np.floor(raw).astype(int)
    q[np.argsort(-(raw-q),kind="stable")[:budget-int(q.sum())]] += 1
    assert q.sum()==budget
    return q


def main():
    data = load(NEW_2023,(2023,),len(list(NEW_2023.glob("2023_fire_*.npz"))),NEW_2023)
    loader,y,mask = prepare(data)
    far = mask & (data[0][:,1]<1/16)
    truth = y[far]==1
    groups,ids = np.unique(data[2],return_inverse=True)
    event = np.repeat(ids.ravel(),far.sum((1,2)))
    assert truth.sum()==389 and len(groups)==37
    model = BandGraph().to(DEVICE)
    ref = json.loads((OUT/"evaluation.json").read_text())["2023_remaining"]
    results = {}
    for key in ("bands","ssl"):
        for suffix,seeds in (("_old",SEEDS),("",NEW)):
            z = np.zeros(len(event))
            for seed in seeds:
                root = folder(key,seed) if key=="bands" else CACHE/"ssl"/f"seed_{seed}"
                model.load_state_dict(torch.load(root/"best.pt",map_location="cpu",weights_only=True))
                z += predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())[far]
            order = np.random.default_rng(42).permutation(mask.sum())
            perm = order[far[mask][order]]
            idx = np.cumsum(far[mask])[perm]-1
            rank = idx[np.argsort(-z[idx],kind="stable")]
            row = {}
            for budget in (ref[key+suffix]["far_alerts"],int(truth.size//100)):
                quotas = allocate(event,budget)
                hit = rank[:budget][truth[rank[:budget]]]
                pooled = np.bincount(event[hit],minlength=len(groups))
                strat = [int(truth[rank[event[rank]==i][:n]].sum()) for i,n in enumerate(quotas)]
                row[budget] = dict(global_hits=int(pooled.sum()),local_hits=sum(strat),
                    events={str(g):[int(n),int(a),int(b),c] for g,n,a,b,c in zip(groups,
                       np.bincount(event[truth],minlength=len(groups)),quotas,pooled,strat) if n})
                print(key+suffix,budget,pooled.sum(),sum(strat),flush=True)
            assert row[ref[key+suffix]["far_alerts"]]["global_hits"]==ref[key+suffix]["far_hits"]
            results[key+suffix] = row
    (OUT/"allocation.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
