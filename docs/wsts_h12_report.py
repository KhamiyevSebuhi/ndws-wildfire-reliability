"""H12 aggregate metrics from matched full and event-held runs."""
import json
from pathlib import Path
from statistics import mean
from .wsts_h8_report import table, COHORTS

ROOT = Path("runs/wsts_h12")
ARMS = ["archive","standard","hybrid","distance"]


def read(group, name):
    return json.loads((ROOT/"results"/group/f"{name}.json").read_text())


def divergence(r):
    u,v = r["curve"][-2:]
    return v["train"]["ap"]>u["train"]["ap"] and v["val"]["ap"]<u["val"]["ap"]


def report():
    print("""# H12 Distance-aware ranking

Primary AP-new includes valid new pixels over five pixels from current fire with no detection on the same pixel in the preceding four days. Archive is the retained reference. Standard uses H5 unaveraged BCE reruns. Hybrid replays H10 at weight 0.25. Distance uses the same fixed-band network and weighted BCE over all valid pixels, with 0.25 times the average pairwise ranking loss within populated distance bands (5,15] and (15,infinity). There are no cross-band comparisons. Split the sample caps of 128 positives and 4096 negatives equally across bands containing both classes. Use the full caps for one active band and BCE alone if neither is active.

Use 566 windows, 95 events, batch 8, 680 updates, dropout 0.15 and cosine decay. Select highest clean 2018 validation AP within 5% of minimum validation BCE. Check sensitivity to selecting on validation AP alone. A and B ensemble seeds 42-44 and 45-47 separately. Held events use three seed-48 fits with proportional budgets. These cohorts have been used for development.""")
    ds = [read(g,"2023_remaining") for g in "01"]
    cv = read("cv","cv")
    metrics = ["ap","hits","false_alarms","far_alerts","far_hits","fixed_far_hits","far_ap"]
    for title,data,cols in [("Additional 2023, means across groups",ds,metrics),
                            ("Held events, pooled AP and equal-fold macro AP",[cv],["macro",*metrics])]:
        table(title,["Metric",*ARMS],
              ([m,*[format(mean(d["pooled"][k][m] for d in data),".7f" if m in ("ap","macro","far_ap") else ".1f") for k in ARMS]] for m in cols))
    print("""
Additional 2023 includes 191 windows with 877 positives and 29,975 alerts. Far refers to over 15 pixels. Far hits use the overall top 1% budget. Fixed far hits hold distant alert count equal to archive within each group. Far AP ranks only distant pixels.""")
    for policy in ("pooled","ap_only"):
        arms = ARMS if policy=="pooled" else ARMS[1:]
        table("AP by cohort with "+("primary" if policy=="pooled" else "AP-only")+" selection",["Cohort","Group",*arms],
              ([c,label,*[f"{d[k]['ap']:.7f}" for k in arms]] for c in COHORTS
               for g,label in zip("01","AB") for d in [read(g,c)[policy]]))
    table("Additional 2023 paired AP differences, distance minus control, 95% intervals from 2000 event resamples",
          ["Group",*ARMS[:-1]],([label,*[" to ".join(f"{x:+.7f}" for x in d["pooled"]["distance"]["ci_"+ref]) for ref in ARMS[:-1]]]
          for label,d in zip("AB",ds)))
    train = json.loads((ROOT/"training.json").read_text())
    rows = []
    for arm in ARMS[1:]:
        runs = [train[f"seed_{i}"][arm] for i in range(42,48)]
        folds = [train[f"fold_{i}"][arm] for i in range(3)]
        best = [next(v for v in r["curve"] if v["step"]==r["selected"]) for r in runs]
        flags = [str(i) for i,r in enumerate(runs,42) if divergence(r)]
        rows.append([arm,", ".join(flags) or "none",sum(r["warning"] for r in runs),
                     sum(divergence(r) for r in folds),sum(r["warning"] for r in folds),
                     *[f"{mean(v[s]['ap'] for v in group):.6f}" for group in [best,[r["curve"][-1] for r in runs]] for s in ("train","val")]])
    table("Individual mean AP and late divergence",["Arm","AP flags (seeds)","Any /6","AP folds /3","Any folds /3","Selected train","Selected val","Last train","Last val"],rows)
    print("""
AP flags indicate training AP rose while validation AP fell in the final interval. Any flag also includes falling training BCE with rising validation BCE. Four checks give limited resolution. Validation is used for selection.""")
    counts = ["both","near","far","neither"]
    table("Active ranking bands over six full fits",counts,
          [[sum(r["distance"]["band_batches"][k] for key,r in train.items() if key.startswith("seed_")) for k in counts]])
    print("\nRun python -m docs.wsts_h12, python -m docs.wsts_h12_eval and python -m docs.wsts_h12_report with the saved controls. [Curves](../runs/wsts_h12/training.json) and [scores](../runs/wsts_h12/results/).")


if __name__=="__main__":
    report()
