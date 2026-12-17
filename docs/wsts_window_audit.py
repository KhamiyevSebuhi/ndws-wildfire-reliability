"""Separate within-window localization from pooled ranking on frozen WSTS predictions."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .final_benchmark import (CONTROL, MODEL, SEEDS, DATA_2016, DATA_2022, DATA_2023,
    NEW_2023, WIND, load_experiment_windows, far_mask, past_fire, tensors, predict, average_precision)


def audit(name, folder, wind, year):
    data = load_experiment_windows((year,), len(list(folder.glob(f"{year}_fire_*.npz"))),
                                   data_dir=folder, wind_dir=wind)
    x, y, events = data
    mask = far_mask(data) & ~past_fire(data)
    pos = (y == 1) & mask
    counts = pos.sum((1,2))
    by_event = sorted((int(counts[events == e].sum()) for e in np.unique(events)), reverse=True)
    reference = json.loads(Path("results/final_model_benchmark/summary.json").read_text())["wsts"]["splits"][name]
    assert (mask.sum(), pos.sum()) == (reference["primary_pixels"], reference["primary_positive"])
    out = dict(windows=len(y), events=len(by_event), positive_events=sum(v>0 for v in by_event),
               positive_windows=int((counts>0).sum()), positives=int(pos.sum()), pixels=int(mask.sum()),
               largest_event=by_event[0], top3=sum(by_event[:3]),
               within_10px=int((pos & (x[:,1]>=np.float32(1/11))).sum()))
    def metrics(s):
        values = [average_precision(a[m], b[m]) for a,b,m,n in zip(s,pos,mask,counts) if n]
        return dict(pooled=float(average_precision(s[mask], pos[mask])), positive_window_macro=float(np.mean(values)),
                    positive_weighted=float(np.average(values, weights=counts[counts>0])))
    out["distance"] = metrics(x[:,1])
    assert abs(out["distance"]["pooled"]-reference["primary_nearest_fire_baseline"]["ap"]) < 1e-8
    loader = DataLoader(tensors(x,y,5),batch_size=8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for seed in SEEDS:
        model = MODEL().to(device)
        model.load_state_dict(torch.load(CONTROL/"5_day"/f"seed_{seed}"/"5_day.pt",map_location="cpu",weights_only=True))
        s = predict(model, loader, device, device.type=="cuda" and torch.cuda.is_bf16_supported())
        row = metrics(s)
        mass = (s.astype(np.float64)*mask).sum((1,2))
        for label, exponent in [("half",0.5),("unit",1.0)]:
            adjusted = s / np.maximum(mass[:,None,None],1e-12)**exponent
            row[label] = float(average_precision(adjusted[mask],pos[mask]))
        row["empty_share_top1"] = float((counts[np.unravel_index(
            np.flatnonzero(mask)[np.argpartition(s[mask],-int(mask.sum()//100))[-int(mask.sum()//100):]],mask.shape)[0]]==0).mean())
        rows.append(row)
    out["unet_seeds"] = rows
    out["unet"] = {k: float(np.mean([v[k] for v in rows])) for k in rows[0]}
    print(name,out,flush=True)
    return out


if __name__ == "__main__":
    cases = {"2023_remaining": (NEW_2023, NEW_2023, 2023), "2023_original": (DATA_2023, DATA_2023, 2023),
             "2022": (DATA_2022, WIND, 2022), "2016": (DATA_2016, DATA_2016, 2016)}
    results = {name:audit(name,*args) for name,args in cases.items()}
    Path("docs/wsts_window_audit.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
