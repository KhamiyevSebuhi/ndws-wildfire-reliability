"""H13 paired clean and simulated-gap results."""
import json
from pathlib import Path
from statistics import mean
import sys
import numpy as np
from .wsts_h12_report import divergence, table, COHORTS

ROOT = Path("runs/wsts_h13")
PARENTS = {"13.1":"hybrid","13.2":"distance","13.3":"12.2"}
EXTRA = "2023_remaining"


def paths(mode,g,c,v):
    n = 3 if c==EXTRA and v=="block" else 1
    return [ROOT/mode/"results"/g/f"{c}_{v}_{i}.json" for i in range(n)]


def metric(mode,k,c,v,m="ap",groups="01"):
    return mean(json.loads(p.read_text())["pooled"][k][m]
                for g in groups for p in paths(mode,g,c,v))


def interval(mode,g,v,ref):
    deltas = []
    for path in paths(mode,g,EXTRA,v):
        with np.load(path.with_suffix(".npz")) as b:
            deltas.append(b[mode]-b[ref])
    diff = np.mean(deltas,axis=0)
    np.testing.assert_allclose(diff[0],metric(mode,mode,EXTRA,v,groups=g)-metric(mode,ref,EXTRA,v,groups=g))
    return " to ".join(f"{x:+.7f}" for x in np.nanpercentile(diff[1:],[2.5,97.5]))


def curves(k):
    if k in PARENTS:
        return json.loads((ROOT/k/"training.json").read_text())
    if k=="12.2":
        return json.loads(Path("runs/wsts_h12_sweep/12.2/training.json").read_text())
    return {key:r[k] for key,r in json.loads(Path("runs/wsts_h12/training.json").read_text()).items()}


def report(modes):
    arms = [(modes[0],"archive")]+[(m,k) for m in modes for k in (PARENTS[m],m)]
    print("""# H13 Block masking for ranking models

Archive is the original fixed-band reference. H13.1 adds block masking to the global 0.25 hybrid. H13.2 uses the H12 within-band 0.25 ranking loss. H13.3 uses H12.2 with weight decay 0.001. Every trial is trained independently using the same parent settings and matched masking draws.

Attempt H7 block deletion on 25% of training draws. Remove current detections in a 32 by 32 crop around a randomly selected source, clear their detection times and recompute proximity. No hidden geometry is passed into the network. Use clean inputs for loss eligibility and distance bands, leaving target values, weather, historical observations and crop fixed. Check batch counts against the corresponding parent and deletion counts against H7.

Use 566 windows across 95 events, batch 8, 680 updates and three proportional held-event folds at seed 48. Select maximum primary AP within 5% of minimum validation weighted BCE on clean 2018 data. Primary AP-new covers valid pixels beyond five pixels from current fire with no detection there in the preceding four days. Group A averages predictions for seeds 42-44 and B for 45-47. Report means across these two group metrics. The 191 additional 2023 windows have 877 eligible positives. Block evaluation attempts deletion on every window with the same draws for all models, three draws on additional 2023 and one elsewhere. This is a synthetic stress test on reused development cohorts.""")
    views = ("clean","block")
    for c,cols,groups,title in [(EXTRA,["ap","hits","far_hits","fixed_far_hits","far_ap"],"01","Additional 2023"),
                                 ("cv",["ap","macro","hits","far_hits","fixed_far_hits","far_ap"],["cv"],"Held events")]:
        table(title,["View","Metric",*[k for _,k in arms]],
              ([v,col,*[format(metric(m,k,c,v,col,groups),".7f" if col in ("ap","macro","far_ap") else ".1f") for m,k in arms]]
               for v in views for col in cols))
    print("""
The overall top 1% gives 29,975 alerts on additional 2023. Far hits beyond 15 pixels share this global budget. Fixed far hits instead match the archive distant count per group and draw. Macro weights each fold equally.""")
    table("Mean AP by cohort",["Cohort","View",*[k for _,k in arms]],
          ([c,v,*[f"{metric(m,k,c,v):.7f}" for m,k in arms]] for c in COHORTS for v in views))
    table("Additional 2023 paired AP differences, 95% intervals over 2000 event draws",
          ["Trial","Group","View","Parent AP","Trial AP","vs parent","vs archive"],
          ([m,label,v,*[f"{metric(m,k,EXTRA,v,groups=g):.7f}" for k in (PARENTS[m],m)],interval(m,g,v,PARENTS[m]),interval(m,g,v,"archive")]
           for m in modes for g,label in zip("01","AB") for v in views))
    print("\nIntervals average paired differences over identical event draws across masks. They are conditional on ensembles and simulated gaps and unadjusted for multiple comparisons.")
    rows = []
    for k in ["standard",*[k for _,k in arms[1:]]]:
        t = curves(k)
        runs = [t[f"seed_{i}"] for i in range(42,48)]
        folds = [t[f"fold_{i}"] for i in range(3)]
        best = [next(v for v in r["curve"] if v["step"]==r["selected"]) for r in runs]
        flags = [str(i) for i,r in enumerate(runs,42) if divergence(r)]
        rows.append([k,", ".join(flags) or "none",sum(r["warning"] for r in runs),
                     sum(divergence(r) for r in folds),sum(r["warning"] for r in folds),
                     *[f"{mean(v[s]['ap'] for v in group):.6f}" for group in [best,[r["curve"][-1] for r in runs]] for s in ("train","val")]])
    table("Clean individual mean AP and late divergence",["Arm","AP flags (seeds)","Any /6","AP folds /3","Any folds /3","Selected train","Selected val","Last train","Last val"],rows)
    print("""
Standard is the matched BCE rerun. AP flags indicate training AP rose while validation AP fell in the final interval. Any flag also includes falling training BCE with rising validation BCE. Four checks give limited resolution. Validation is used for checkpoint selection.

Run python -m docs.wsts_h13, python -m docs.wsts_h13_eval and python -m docs.wsts_h13_report with the saved controls. [Training and scores](../runs/wsts_h13/).""")


if __name__=="__main__":
    report(sys.argv[1:] or list(PARENTS))
