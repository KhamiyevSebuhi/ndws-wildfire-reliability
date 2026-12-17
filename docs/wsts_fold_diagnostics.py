"""Diagnose variation across the original out-of-fold control predictions."""
import json
import numpy as np
import torch
from .wsts_band_regularization_cv import (OUT, EXP, expanded_data, event_folds, prepare,
    DEVICE, BandGraph, predict, score)
from .wsts_v1_regularization_eval import average_precision
from .final_benchmark import top_one_percent


def breakdown(data,s,y,mask):
    x,_,events = data
    pos = mask & (y==1)
    dist = x[:,1]
    hot = pos.any((1,2))
    alert = np.zeros_like(mask)
    indices = top_one_percent(s[mask],np.random.default_rng(42).permutation(int(mask.sum())))
    alert.flat[np.flatnonzero(mask)[indices]] = True
    per_event = sorted([(int(pos[events==e].sum()),str(e)) for e in np.unique(events)],reverse=True)
    within = [average_precision(s[i][mask[i]],pos[i][mask[i]]) for i in np.flatnonzero(hot)]
    result = dict(windows=len(y),positive_windows=int(hot.sum()),eligible=int(mask.sum()),
        positives=int(pos.sum()),prevalence=float(pos.sum()/mask.sum()),top_events=per_event[:5],
        distance_ap=score(dist,y,mask)["ap"],model_ap=score(s,y,mask)["ap"],
        mean_within_positive=float(np.mean(within)),
        positive_windows_only_ap=score(s[hot],y[hot],mask[hot])["ap"],
        empty_window_alert_fraction=float(alert[~hot].sum()/alert.sum()))
    for label,region in (("5to15",dist>=1/16),("over15",dist<1/16)):
        result[label] = dict(positives=int((pos&region).sum()),hits=int((alert&pos&region).sum()),
                             alerts=int((alert&region).sum()))
    # Label-independent window percentile control. Preserve ties using average ranks.
    from scipy.stats import rankdata
    percentile = np.zeros_like(s,dtype=np.float64)
    for i in range(len(s)):
        valid = mask[i]
        if valid.any():
            percentile[i,valid] = rankdata(s[i,valid],method="average")/valid.sum()
    result["percentile"] = score(percentile,y,mask)
    result["alert_events"] = sorted([(int(alert[events==e].sum()),str(e),
        int(pos[events==e].sum()),int((alert[events==e]&pos[events==e]).sum()))
        for e in np.unique(events)],reverse=True)[:5]
    result["largest_event_alerts"] = int(alert[events==per_event[0][1]].sum())
    result["largest_event_hits"] = int((alert&pos)[events==per_event[0][1]].sum())
    largest = events!=per_event[0][1]
    result["without_largest_event_ap"] = score(s[largest],y[largest],mask[largest])["ap"]
    return result


if __name__=="__main__":
    data,_,_ = expanded_data(json.loads((EXP/"training.json").read_text())["variants"])
    ref = json.loads((OUT/"folds.json").read_text())
    rows = {}
    for i,held in enumerate(event_folds(data[2])):
        part = tuple(a[held] for a in data)
        loader,y,mask = prepare(part)
        assert sorted(set(part[2]))==ref[str(i)]["held"]
        model = BandGraph().to(DEVICE)
        model.load_state_dict(torch.load(OUT/"folds"/str(i)/"control"/"best.pt",
                                         map_location="cpu",weights_only=True))
        s = predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())
        rows[i] = breakdown(part,s,y,mask)
        np.testing.assert_allclose(rows[i]["model_ap"],ref[str(i)]["control"]["metrics"]["ap"],atol=1e-8)
        print(i,rows[i]["model_ap"],flush=True)
    (OUT/"fold_diagnostics.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
