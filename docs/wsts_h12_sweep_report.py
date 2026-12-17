"""H12 sequential sweep report. Accept a variant name to inspect partial results."""
import json
from pathlib import Path
from statistics import mean
import sys
from .wsts_h12_report import divergence, table, COHORTS, ROOT as BASE

ROOT = Path("runs/wsts_h12_sweep")
CONTROLS = ["archive","standard","hybrid","distance"]
VARIANTS = ["12.1","12.2","12.3","12.4"]


def results(mode,group,name,policy="pooled"):
    p = BASE if mode in CONTROLS else ROOT/mode
    data = json.loads((p/"results"/group/f"{name}.json").read_text())
    return data[policy][mode]


def report(variants):
    arms = CONTROLS+variants
    print("""# H12.1 through H12.4

Primary AP-new is measured on valid pixels more than five pixels from current fire with no detection there during the preceding four days. Archive is the retained fixed-band baseline, standard the H5 matched rerun, hybrid the global 0.25 ranking model, distance the original H12. Each trial starts from the H12 recipe independently.

| Trial | Single change |
|---|---|
| 12.1 | Bottleneck dropout from 0.15 to 0.25 |
| 12.2 | AdamW decay from 0.0001 to 0.001 |
| 12.3 | Within-band ranking coefficient from 0.25 to 0.10 |
| 12.4 | 0.125 global ranking plus 0.125 within-band ranking |

The weighted BCE term stays fixed. H12.4 uses the full sampling caps for each ranking term with separate RNGs seeded like their parent experiments. Within-band ranking averages active bands (5,15] and over 15. A missing term contributes zero. All methods use the same backbone, 566 windows from 95 training events, 680 updates at batch 8 and cosine decay. Held events use seed 48 with proportional budgets. Each new run checks its band availability against H12. Replayed control metrics are checked against their saved values.

Primary checkpoint selection maximizes 2018 validation AP within 5% of minimum validation weighted BCE. AP-only selection is a sensitivity check. Groups A and B average predictions within seeds 42-44 and 45-47 separately. All cohorts have been examined during previous experiments.""")
    def average(k,c,m="ap",policy="pooled"):
        return mean(results(k,g,c,policy)[m] for g in "01")
    metrics = ["ap","hits","far_alerts","far_hits","fixed_far_hits","far_ap"]
    for name,cols,fn in [("Additional 2023 group means",metrics,lambda k,m:average(k,"2023_remaining",m)),
                         ("Held events",["macro",*metrics],lambda k,m:results(k,"cv","cv")[m])]:
        table(name,["Metric",*arms],([m,*[format(fn(k,m),".7f" if m in ("ap","macro","far_ap") else ".1f") for k in arms]] for m in cols))
    print("""
The 191 additional 2023 windows have 877 eligible positives and 29,975 alerts at 1%. Far hits use the same global budget and count true positives beyond 15 pixels. Fixed far hits instead match the distant alert count of archive within each group. Macro averages fold AP equally. Pooled AP ranks held predictions across folds.""")
    table("Mean primary AP",["Cohort",*arms],
          ([c,*[f"{average(k,c):.7f}" for k in arms]] for c in COHORTS))
    for policy in ("pooled","ap_only"):
        keys = arms if policy=="pooled" else arms[1:]
        table("Group AP with "+("primary" if policy=="pooled" else "validation AP-only")+" selection",["Cohort","Group",*keys],
              ([c,label,*[format(results(k,g,c,policy)["ap"],".7f") for k in keys]] for c in COHORTS for g,label in zip("01","AB")))
    table("Additional 2023 paired AP differences, trial minus control, 95% intervals from 2000 event draws",
          ["Trial","Group","archive","hybrid","distance"],([k,label,*[" to ".join(f"{x:+.7f}" for x in results(k,g,"2023_remaining")["ci_"+ref]) for ref in ("archive","hybrid","distance")]]
          for k in variants for g,label in zip("01","AB")))
    print("\nIntervals are conditional on these ensembles and unadjusted for multiple comparisons.")
    rows = []
    for k in arms[1:]:
        t = json.loads(((BASE if k in CONTROLS else ROOT/k)/"training.json").read_text())
        def get(key):
            return t[key][k] if k in CONTROLS else t[key]
        runs = [get(f"seed_{i}") for i in range(42,48)]
        folds = [get(f"fold_{i}") for i in range(3)]
        best = [next(v for v in r["curve"] if v["step"]==r["selected"]) for r in runs]
        flags = [str(i) for i,r in enumerate(runs,42) if divergence(r)]
        rows.append([k,", ".join(flags) or "none",sum(r["warning"] for r in runs),
                     sum(divergence(r) for r in folds),sum(r["warning"] for r in folds),
                     *[f"{mean(v[s]['ap'] for v in group):.6f}" for group in [best,[r["curve"][-1] for r in runs]] for s in ("train","val")]])
    table("Individual mean AP and late divergence",["Arm","AP flags (seeds)","Any /6","AP folds /3","Any folds /3","Selected train","Selected val","Last train","Last val"],rows)
    print("""
AP flags mark rising training AP with falling validation AP between the final two checks. Any flag includes falling training BCE with rising validation BCE. Four checks give limited resolution. Checkpoint selection uses validation.

Run python -m docs.wsts_h12_sweep followed by python -m docs.wsts_h12_sweep_eval and python -m docs.wsts_h12_sweep_report with saved controls. [Curves and scores](../runs/wsts_h12_sweep/).""")


if __name__=="__main__":
    report(sys.argv[1:] or VARIANTS)
