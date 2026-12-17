"""Hold alert count beyond 15 pixels equal to archive in event CV."""
import json
import numpy as np
import torch
from .wsts_h10_eval import (OUT, OOF, STANDARD, MODES, ARMS, DEVICE, BandGraph, training,
                            event_folds, prepare, predict, top_one_percent)


def main():
    cv = json.loads((OUT/"results/cv/cv.json").read_text())["pooled"]
    x,y,ids = training()
    mask = prepare((x,y,ids))[2]
    far = x[:,1]<1/16
    order = np.random.default_rng(42).permutation(mask.sum())
    truth = y[mask]==1
    distant = far[mask]
    budget = cv["archive"]["far_alerts"]
    model = BandGraph().to(DEVICE)
    results = {}
    for arm in ARMS:
        scores = np.zeros_like(y,dtype=np.float64)
        for i,h in enumerate(event_folds(ids)):
            key = f"fold_{i}"
            root = OOF/key if arm=="archive" else STANDARD/key if arm=="standard" else OUT/key/arm
            model.load_state_dict(torch.load(root/"best.pt",map_location="cpu",weights_only=True))
            loader = prepare((x[h],y[h],ids[h]))[0]
            scores[h] = predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
        s = scores[mask]
        ix = top_one_percent(s,order)
        assert int((truth[ix]&distant[ix]).sum())==cv[arm]["far_hits"]
        candidates = order[distant[order]]
        chosen = candidates[np.argsort(-s[candidates],kind="stable")[:budget]]
        results[arm] = int(truth[chosen].sum())
    assert results["archive"]==cv["archive"]["far_hits"]
    print(budget,results)
    (OUT/"fixed_far.json").write_text(json.dumps(dict(budget=budget,hits=results),indent=2))


if __name__=="__main__":
    main()
