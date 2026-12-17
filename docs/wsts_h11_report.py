"""Summarize the four H11 coefficients, both selection rules and late divergence."""
import json
from pathlib import Path
from statistics import mean
from .wsts_h8_report import table, COHORTS

ROOT = Path("runs/wsts_h11")
ARMS = ["archive","standard","0.05","0.10","0.25","0.50"]


def read(group,name):
    return json.loads((ROOT/"results"/group/f"{name}.json").read_text())


def report():
    print("""# H11 Ranking loss weight

Primary AP-new covers valid pixels more than five pixels from the current detections with no detection there during the previous four days. All cohorts have been used in development. Archive is the retained fixed-band model. Standard is the matched H5 unaveraged rerun with zero ranking weight.

Weighted BCE with positive weight 20 on all valid pixels plus the indicated coefficient times mean softplus of negative minus positive logits in the primary mask. Use at most 128 positives and 4096 negatives per batch with the same sampling seeds. No pairs means BCE alone. Preserve 566 windows from 95 events, 680 updates, batch 8, dropout 0.15 and cosine decay. The 0.25 arm reuses the nine H10 hybrid checkpoints. Re-evaluation checks their AP and hits against both saved selection rules. The three other coefficients have nine new fits each.

Primary selection maximizes 2018 validation AP within 5% of minimum validation weighted BCE. A sensitivity analysis selects by validation AP alone. A and B average predictions within seeds 42-44 and 45-47 separately. Group means below average the two resulting metrics. Held event folds train separately with seed 48 and proportional budgets.""")
    groups = [read(g,"2023_remaining") for g in "01"]
    table("Additional 191 windows in 2023, 877 positives",["Metric",*ARMS],
          ([m,*[format(mean(d["pooled"][k][m] for d in groups),fmt) for k in ARMS]]
           for m,fmt in [("ap",".7f"),("hits",".1f"),("false_alarms",".1f"),("far_alerts",".1f"),("far_hits",".1f"),("fixed_far_hits",".1f")]))
    print("\nUse 29,975 alerts across the primary region. Far hits are beyond 15 pixels within that budget. Fixed far hits instead use the archive distant alert count for each group separately.")
    for policy in ("pooled","ap_only"):
        arms = ARMS if policy=="pooled" else ARMS[1:]
        table("AP by cohort with "+("primary" if policy=="pooled" else "AP-only")+" selection",["Cohort","Group",*arms],
              ([c,label,*[f"{d[k]['ap']:.7f}" for k in arms]] for c in COHORTS
               for g,label in zip("01","AB") for d in [read(g,c)[policy]]))
    table("Additional 2023 paired AP differences, 95% intervals from 2000 event resamples",
          ["Group","Control",*ARMS[2:]],([label,ref,*[" to ".join(f"{x:+.7f}" for x in d["pooled"][k]["ci_"+ref]) if k!=ref else "-" for k in ARMS[2:]]]
          for label,d in zip("AB",groups) for ref in ("archive","standard","0.25")))
    print("\nIntervals condition on the ensembles and are unadjusted for multiple comparisons.")
    cv = read("cv","cv")
    table("Held events",["Policy","Metric",*ARMS],
          ([p,m,*[format(cv[p][k][m],".6f" if m in ("ap","macro","far_ap") else "d") if k in cv[p] else "-" for k in ARMS]]
           for p in ["pooled","ap_only"] for m in ["ap","macro","hits","far_hits","far_alerts","far_ap","fixed_far_hits"] if m in cv[p]["standard"]))
    print("\nMacro weights each fold equally. Pooled AP ranks predictions across folds and can depend on score offsets.")
    t = json.loads((ROOT/"training.json").read_text())
    rows = []
    for a in ARMS[1:]:
        runs = [t[f"seed_{i}"][a] for i in range(42,48)]
        best = [next(v for v in r["curve"] if v["step"]==r["selected"]) for r in runs]
        flags = []
        for i,r in enumerate(runs,42):
            first,last = r["curve"][-2:]
            if last["train"]["ap"]>first["train"]["ap"] and last["val"]["ap"]<first["val"]["ap"]:
                flags.append(str(i))
        rows.append([a,", ".join(flags) or "none",sum(r["warning"] for r in runs),
                     sum(t[f"fold_{i}"][a]["warning"] for i in range(3)),
                     *[f"{mean(v[s]['ap'] for v in group):.6f}" for group in [best,[r["curve"][-1] for r in runs]] for s in ("train","val")]])
    table("Individual mean AP and late divergence",["Arm","AP flags (seeds)","Any flag /6","Folds /3","Selected train","Selected val","Last train","Last val"],rows)
    print("""
AP flags identify rising training AP with falling validation AP in the last interval. Any flag includes falling training BCE and rising validation BCE. Four checks provide limited resolution. Validation was used to choose checkpoints.

Run python -m docs.wsts_h11, python -m docs.wsts_h11_eval and python -m docs.wsts_h11_report with existing controls. [Training curves](../runs/wsts_h11/training.json) and [scores](../runs/wsts_h11/results/).""")


if __name__=="__main__":
    report()
