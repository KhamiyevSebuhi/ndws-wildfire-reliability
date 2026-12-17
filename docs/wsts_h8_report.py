"""Render the H8 comparisons from evaluation JSONs."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path("runs/wsts_h8")
ARMS = ["archive","standard","shift","blur","both"]
COHORTS = ["2023_remaining","2023_original","2022","2016","validation"]
VIEWS = ["full","clean","shifted","up","down","left","right"]


def read(group,name):
    return json.loads((ROOT/"results"/group/f"{name}.json").read_text())


def table(title,header,rows):
    print(f"\n## {title}\n")
    print("| "+" | ".join(header)+" |")
    print("|"+"---|"*len(header))
    for row in rows:
        print("| "+" | ".join(map(str,row))+" |")


def report():
    print("""# H8 Spatial shifts and BlurPool

Primary outcome is AP-new on valid pixels more than five pixels from current fire with no detection there on the preceding four days. The archived fixed-band graph is the retained baseline. Standard is the matched H5 unaveraged rerun. No new trainable parameters.

For shift training, translate all ten channels and the target together by one pixel in a uniformly chosen cardinal direction on half of draws in expectation. Fill exposed inputs with zero and exclude exposed targets from loss. BlurPool uses a dense 2 by 2 max followed by a reflected separable [1,2,1]/4 low-pass filter with stride two in each encoder stage. The graph still uses its original patch grid. Both combines the interventions with identical shifts to shift-only training.

Use 566 windows from 95 events, batch 8, 680 updates, dropout 0.15 and cosine decay. Select on clean 2018 validation AP within 5% of minimum validation weighted BCE. Event folds have proportional budgets and seed 48. A and B average predictions within seeds 42-44 and 45-47 separately. These cohorts have been used for development.

Full scores use all original eligible pixels. Clean and shifted share the same original mask excluding one pixel on each edge. Inverse-register predictions before scoring. Shifted averages four separate metrics without ensembling directions. Edge context can change. This tests whole-image translations, leaving relative channel alignment intact.""")
    groups = [read(g,"2023_remaining") for g in ("0","1")]
    print(f"\nAdditional 2023 has {groups[0]['windows']} windows. The common interior has {groups[0]['eligible']} eligible pixels, {groups[0]['clean']['archive']['positives']} positives and {groups[0]['clean']['archive']['alerts']} alerts at 1%.")
    for metric,fmt,views in [("ap",".7f",VIEWS),("hits",".2f",VIEWS[:3]),("far_hits",".2f",VIEWS[:3]),("mae",".7f",["shifted"])]:
        table("Additional 2023 mean "+metric,["View",*ARMS],
              ([v,*[format(mean(d[v][a][metric] for d in groups),fmt) for a in ARMS]] for v in views))
    print("\nFar hits beyond 15 pixels share the overall alert budget. MAE measures absolute score change from the registered clean prediction.")
    table("AP by cohort",["Cohort","Group","Input",*ARMS],
          ([c,label,v,*[f"{d[v][a]['ap']:.6f}" for a in ARMS]] for c in COHORTS
           for g,label in zip("01","AB") for d in [read(g,c)] for v in VIEWS[:3]))
    cv = read("cv","cv")
    table("Event-held AP",["Aggregation","Input",*ARMS],
          ([metric,v,*[f"{cv[v][a][metric]:.6f}" for a in ARMS]] for metric in ["ap","macro"] for v in ["clean","shifted"]))
    print("\nAP pools held predictions. Macro gives each fold equal weight.")
    table("Paired AP differences versus archive, 95% intervals from 2000 event resamples",
          ["Group","Input",*ARMS[2:]],([label,v,*[" to ".join(f"{x:+.6f}" for x in d[v][a]["ci_archive"]) for a in ARMS[2:]]]
          for label,d in zip("AB",groups) for v in ["clean","shifted"]))
    t = json.loads((ROOT/"training.json").read_text())
    rows = []
    for a in ARMS[1:]:
        runs = [t[f"seed_{i}"][a] for i in range(42,48)]
        best = [next(v for v in r["curve"] if v["step"]==r["selected"]) for r in runs]
        rows.append([a,", ".join(str(i) for i,r in enumerate(runs,42) if r["warning"]) or "none",
                     sum(t[f"fold_{i}"][a]["warning"] for i in range(3)),
                     *[f"{mean(v[s]['ap'] for v in group):.6f}" for group in [best,[r["curve"][-1] for r in runs]] for s in ("train","val")]])
    table("Individual mean AP and late warnings",["Arm","Seeds flagged","Folds flagged","Selected train","Selected val","Last train","Last val"],rows)
    print("""
Flag when training AP rises while validation AP falls or training BCE falls while validation BCE rises between the final two checks. Four checks provide limited resolution. Validation is used for selection.

Run python -m docs.wsts_h8, python -m docs.wsts_h8_eval and python -m docs.wsts_h8_report with existing controls. See [training](../runs/wsts_h8/training.json) and [scores](../runs/wsts_h8/results/).""")


if __name__=="__main__":
    report()
