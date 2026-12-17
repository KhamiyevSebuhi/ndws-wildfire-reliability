"""Equal-weight pixel-score ensembles on the matched six-seed WSTS cohorts."""
import json
from pathlib import Path

import numpy as np

from .wsts_v1_replication_eval import (
    OUT as REFERENCE, EXTRA, SEEDS, DATA, DATA_2016, DATA_2022, DATA_2023,
    NEW_2023, WIND, FRESH, verify, load, score, far_mask, past_fire,
    rank_metrics, average_precision, resample,
)

OUT = Path("runs/wsts_v1_ensemble")
MEMBERS = (*SEEDS, *EXTRA)


def ensemble(data, mode, reference, mask):
    y = data[1]
    total = np.zeros(y.shape, dtype=np.float64)
    for seed in MEMBERS:
        prediction = score(data, seed, mode)
        if prediction.shape != y.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid {mode} seed {seed}")
        prev = next(r for r in reference["seeds"] if r["seed"] == seed)
        np.testing.assert_allclose(average_precision(prediction[mask], y[mask] == 1),
                                   prev[mode]["ap"], atol=1e-8)
        total += prediction
    return total / len(MEMBERS)


def evaluate(name, folder, wind, year):
    src = "fresh.json" if name == "2022_fresh" else "summary.json"
    ref = json.loads((REFERENCE/src).read_text())["splits"][name]
    n = 12 if name == "validation" else len(list(folder.glob(f"{year}_fire_*.npz")))
    data = load(folder, (year,), n, wind)
    x, y, events = data
    mask = far_mask(data) & ~past_fire(data)
    assert (int(mask.sum()), int((y[mask]==1).sum())) == (ref["pixels"], ref["positives"])
    order = np.random.default_rng(42).permutation(int(mask.sum()))
    groups, ids = np.unique(events, return_inverse=True)
    ng = len(groups)
    draws = np.vstack([np.ones(ng), np.random.default_rng(42).multinomial(ng,np.ones(ng)/ng,2000)])
    result = {k:ref[k] for k in ("data","pixels","positives","distance")}
    bootstrap = {}
    for mode in ("graph","base"):
        if mode == "base":
            x[:,9] = 0
        s = ensemble(data, mode, ref, mask)
        m = rank_metrics(s,y,mask,order)
        m["all_new"] = average_precision(s[y!=-1],y[y!=-1]==1)
        m["member_mean"] = ref["combined"][mode]
        m["gain_pct"] = 100*(m["ap"]/m["member_mean"]["ap"]-1)
        result[mode] = m
        if name in ("2022_fresh","2023_remaining"):
            b = resample(s,y,mask,ids,draws)
            np.testing.assert_allclose(b[0],m["ap"])
            bootstrap[mode] = b[1:]
    result["delta"] = result["graph"]["ap"]-result["base"]["ap"]
    result["relative_pct"] = 100*result["delta"]/result["base"]["ap"]
    if bootstrap:
        d = bootstrap["graph"] - bootstrap["base"]
        result["ci95"] = np.nanpercentile(d,[2.5,97.5]).tolist()
        result["undefined"] = int(np.isnan(d).sum())
    print(name,result["base"]["ap"],result["graph"]["ap"],result["relative_pct"],flush=True)
    return result


if __name__ == "__main__":
    verify()
    OUT.mkdir(parents=True,exist_ok=True)
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2022_fresh":(FRESH,FRESH,2022),"2023_original":(DATA_2023,DATA_2023,2023),
             "2022":(DATA_2022,WIND,2022),"2016":(DATA_2016,DATA_2016,2016)}
    report = dict(seeds=MEMBERS,aggregation="arithmetic mean of sigmoid scores",splits={})
    for name,args in cases.items():
        report["splits"][name] = evaluate(name,*args)
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
