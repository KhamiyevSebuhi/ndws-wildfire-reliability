"""Render H9 selected-checkpoint comparison."""
from statistics import mean
from pathlib import Path
import json
from .wsts_h8_report import table, COHORTS

ROOT = Path("runs/wsts_h9")
ARMS = ["archive","standard","disabled","point"]


def read(group,name):
    return json.loads((ROOT/"results"/group/f"{name}.json").read_text())


def report():
    print("""# H9 Sparse point refinement

This single-pass PointRend-inspired head adds 1,633 parameters. At training and evaluation it takes the 5% of pixels per window nearest zero in weighted-logit space. The shared MLP consumes first encoder features, last decoder features and the original logit. A zero-initialized final layer adds a residual at these locations. Selection is a heuristic for uncertainty. This implementation does not perform iterative subdivision.

Use the same fixed-band backbone and 566 training windows from 95 events, batch 8, 680 updates, cosine decay and dropout 0.15. Select maximum 2018 validation AP within 5% of minimum weighted BCE. Archive is the retained model. Standard uses matched H5 unaveraged reruns. Disabled turns off point corrections on the selected H9 checkpoint with all other weights fixed. This isolates the inference change only.

AP-new covers valid new pixels beyond five pixels from today's fire with no detection there in the prior four days. A and B ensemble predictions for seeds 42-44 and 45-47 separately. All cohorts are reused development data.""")
    groups = [read(g,"2023_remaining") for g in "01"]
    table("Additional 2023 means over A and B",["Metric",*ARMS],
          ([m,*[format(mean(d["pooled"][k][m] for d in groups),fmt) for k in ARMS]]
           for m,fmt in [("ap",".7f"),("hits",".1f"),("edge_hits",".1f"),("far_hits",".1f"),("false_alarms",".1f")]))
    print(f"""
191 windows contain 877 positives including {groups[0]['edge_positives']} boundary positives. Count hits within the same top 29,975 alerts. Far hits are beyond 15 pixels. A boundary positive lacks a fully positive 3 by 3 neighborhood on the target raster. Unknown neighbors and image borders can contribute to this proxy.""")
    table("AP by cohort",["Cohort","Group",*ARMS],
          ([c,label,*[f"{d[k]['ap']:.7f}" for k in ARMS]] for c in COHORTS
           for g,label in zip("01","AB") for d in [read(g,c)["pooled"]]))
    table("Additional 2023 paired AP differences, point minus control, 95% intervals from 2000 event draws",
          ["Group",*ARMS[:-1]],([label,*[" to ".join(f"{x:+.7f}" for x in d["ci_vs_"+k]) for k in ARMS[:-1]]]
          for label,d in zip("AB",groups)))
    cv = read("cv","cv")["pooled"]
    table("Held events with seed 48",["Metric",*ARMS],
          ([m,*[format(cv[k][m],".6f" if m in ("ap","macro") else "d") for k in ARMS]]
           for m in ["ap","macro","hits","edge_hits","far_hits","false_alarms"]))
    print("\nMacro weights three folds equally. AP pools predictions from all three.")
    t = json.loads((ROOT/"training.json").read_text())
    rows = []
    for a in ["standard","point"]:
        runs = [t[f"seed_{i}"][a] for i in range(42,48)]
        best = [next(v for v in r["curve"] if v["step"]==r["selected"]) for r in runs]
        rows.append([a,", ".join(str(i) for i,r in enumerate(runs,42) if r["warning"]) or "none",
                     sum(t[f"fold_{i}"][a]["warning"] for i in range(3)),
                     *[f"{mean(v[s]['ap'] for v in group):.6f}" for group in [best,[r["curve"][-1] for r in runs]] for s in ("train","val")]])
    table("Individual mean AP and late divergence",["Arm","Seeds flagged","Folds flagged","Selected train","Selected val","Last train","Last val"],rows)
    print("""
Flag a rising training AP with falling validation AP or falling training BCE with rising validation BCE at the last interval. The four checks provide limited resolution. Validation is used for selection.

Reproduce with existing controls using python -m docs.wsts_h9, python -m docs.wsts_h9_eval and python -m docs.wsts_h9_report. See [curves](../runs/wsts_h9/training.json) and [scores](../runs/wsts_h9/results/).""")


if __name__=="__main__":
    report()
