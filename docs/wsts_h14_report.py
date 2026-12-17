"""H14 matched shift and overfitting report."""
from pathlib import Path
from statistics import mean
from functools import lru_cache
import json
import sys
from .wsts_h13_report import curves, divergence, table, COHORTS, EXTRA

ROOT = Path("runs/wsts_h14")
PARENTS = {"14.1":"hybrid","14.2":"distance","14.3":"13.2","14.4":"13.3"}


@lru_cache(None)
def read(mode,g,name):
    return json.loads((ROOT/mode/"results"/g/f"{name}.json").read_text())


def metric(mode,k,name,view,m="ap"):
    groups = ["cv"] if name=="cv" else "01"
    return mean(read(mode,g,name)[view][k][m] for g in groups)


def report(modes):
    arms = [(modes[0],"archive")]+[(mode,k) for mode in modes for k in (PARENTS[mode],mode)]
    print("""# H14 BlurPool on four ranking models

The archived fixed-band baseline and all no-blur parents are replayed on identical windows. H14.1 adds BlurPool to the global 0.25 hybrid. H14.2 uses H12 distance-aware ranking. H14.3 and H14.4 use H13.2 and H13.3 respectively with the same training-only block masks. H14.4 retains weight decay 0.001. All other arms use 0.0001. The only change within each pair is a dense 2 by 2 max followed by a fixed separable [1,2,1]/4 low-pass filter with reflection padding and stride two at each encoder stage.

All fits retain the original 566 windows from 95 events, 680 updates, batch size 8, dropout 0.15 and cosine decay. Event folds use proportional budgets and seed 48. Select maximum clean 2018 validation AP within 5% of minimum weighted validation BCE. Primary AP-new uses valid pixels over five pixels from today's fire with no detection at that pixel in the prior four days. The cohorts have been examined previously.

Shift all channels together one pixel up, down, left or right with zero padding, then inverse-register the predictions. Clean and shifted use the same interior with the outer pixel removed. Full includes the original edges. Average metrics over directions, then over two ensembles of seeds 42-44 and 45-47. MAE is the mean absolute score change from clean after registration. A smaller change alone does not imply better ranking.

Additional 2023 contains 191 windows. Its common interior contains 2,901,950 eligible pixels, 858 positives and 29,019 alerts at 1%. Far hits beyond 15 pixels share this budget. Fixed far hits match the archive distant alert count on each view. Macro gives the three held folds equal weight.""")
    for name,title in [(EXTRA,"Additional 2023"),("cv","Held events")]:
        cols = ["ap","hits","far_hits","fixed_far_hits","far_ap"]
        if name=="cv":
            cols.append("macro")
        rows = []
        for v in ["full","clean","shifted"]:
            for m in (["ap"] if v=="full" else cols+["mae"] if v=="shifted" else cols):
                rows.append([v,m,*[format(metric(mode,k,name,v,m),".7f" if m in ("ap","mae","macro","far_ap") else ".2f") for mode,k in arms]])
        table(title,["View","Metric",*[k for _,k in arms]],rows)
    table("AP by cohort",["Cohort","View",*[k for _,k in arms]],
          ([c,v,*[f"{metric(mode,k,c,v):.7f}" for mode,k in arms]] for c in COHORTS for v in ("full","clean","shifted")))
    table("Additional 2023 AP by direction",["Direction",*[k for _,k in arms]],
          ([v,*[f"{metric(mode,k,EXTRA,v):.7f}" for mode,k in arms]] for v in ("up","down","left","right")))
    rows = []
    for mode in modes:
        parent = PARENTS[mode]
        for g,label in zip("01","AB"):
            for v in ("clean","shifted"):
                d = read(mode,g,EXTRA)[v]
                rows.append([mode,label,v,*[f"{d[k]['ap']:.7f}" for k in ("archive",parent,mode)],
                             *[" to ".join(f"{x:+.7f}" for x in d[mode]["ci_"+k]) for k in (parent,"archive")]])
    table("Additional 2023 paired AP differences, 95% intervals from 2000 event draws",
          ["Trial","Group","View","Archive","Parent","Trial","vs parent","vs archive"],rows)
    print("\nIntervals condition on the fitted ensembles and are unadjusted for multiple comparisons.")
    rows = []
    for k in ["standard",*[k for _,k in arms[1:]]]:
        t = json.loads((ROOT/k/"training.json").read_text()) if k in PARENTS else curves(k)
        runs = [t[f"seed_{i}"] for i in range(42,48)]
        folds = [t[f"fold_{i}"] for i in range(3)]
        best = [next(v for v in r["curve"] if v["step"]==r["selected"]) for r in runs]
        flags = [str(i) for i,r in enumerate(runs,42) if divergence(r)]
        rows.append([k,", ".join(flags) or "none",sum(r["warning"] for r in runs),
                     sum(divergence(r) for r in folds),sum(r["warning"] for r in folds),
                     *[f"{mean(v[s]['ap'] for v in group):.6f}" for group in [best,[r['curve'][-1] for r in runs]] for s in ("train","val")]])
    table("Individual mean clean AP and late divergence",["Arm","AP flags (seeds)","Any /6","AP folds /3","Any folds /3","Selected train","Selected val","Last train","Last val"],rows)
    print("""
Standard is the matched BCE rerun. AP flags indicate rising train AP with falling validation AP in the final interval. Any flag includes falling train BCE with rising validation BCE. Four observations limit resolution. Validation is used in selection.

Run python -m docs.wsts_h14, python -m docs.wsts_h14_eval and python -m docs.wsts_h14_report with saved controls. [Curves and metrics](../runs/wsts_h14/).""")


if __name__=="__main__":
    report(sys.argv[1:] or list(PARENTS))
