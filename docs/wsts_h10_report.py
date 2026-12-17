"""Render H10 model selection, transfer and divergence diagnostics."""
from statistics import mean
from pathlib import Path
import json
from .wsts_h8_report import table, COHORTS

ROOT = Path("runs/wsts_h10")
ARMS = ["archive","standard","pair","hybrid","smooth_ap"]


def read(group,name):
    return json.loads((ROOT/"results"/group/f"{name}.json").read_text())


def report():
    print("""# H10 Ranking objectives

Primary AP-new covers valid pixels beyond five pixels from current fire with no detection there during the previous four days. The archived fixed-band model is the retained reference. Standard is the matching unaveraged H5 rerun. Use the same 566 windows, 95 events, batch size 8, dropout 0.15, cosine schedule and 680 updates. Three held event folds use seed 48 with proportional budgets. A and B average scores within seeds 42-44 and 45-47 separately. These cohorts have been used for model development.

## Losses

Each ranking term compares positives and negatives across an entire batch within the primary mask. Sample up to 128 positives and 4096 negatives uniformly without replacement using a separate RNG. This changes the supervised pixel subset for pure ranking, so comparisons include the effect of focusing on distant pixels.

* Pair minimizes mean softplus of negative minus positive logits.
* Hybrid adds 0.25 times pair loss to the original weighted BCE over all valid pixels with positive weight 20.
* Smooth AP minimizes negative log mean soft precision at positive thresholds. Approximate ranks by sigmoid differences at temperature 0.5, count the query itself once and correct the negative count for relative sampling rates. This is a minibatch surrogate. The actual metric uses all eligible pixels and exact tied ranks.

A batch missing either class contributes zero ranking gradient. Hybrid retains BCE. All optimizer steps and schedules are preserved. Rank objectives are invariant to constant logit shifts and do not calibrate probabilities.

## Selection

The primary policy maximizes clean 2018 validation AP within 5% of minimum weighted validation BCE. As a sensitivity check, reselect by validation AP alone for all reruns. Archive remains fixed. Each comparison uses the same ensemble members. No external cohort sets checkpoint choice.""")
    groups = [read(g,"2023_remaining") for g in "01"]
    table("Additional 2023 means over two groups, 191 windows and 877 positives",["Metric",*ARMS],
          ([m,*[format(mean(d["pooled"][k][m] for d in groups),fmt) for k in ARMS]]
           for m,fmt in [("ap",".7f"),("hits",".1f"),("far_hits",".1f"),("false_alarms",".1f")]))
    print("\nFar hits beyond 15 pixels share the global top 1% budget of 29,975 alerts.")
    for policy in ("pooled","ap_only"):
        arms = ARMS if policy=="pooled" else ARMS[1:]
        table("AP by cohort with "+policy+" selection",["Cohort","Group",*arms],
              ([c,label,*[f"{d[k]['ap']:.7f}" for k in arms]] for c in COHORTS
               for g,label in zip("01","AB") for d in [read(g,c)[policy]]))
    table("Additional 2023 paired AP differences with primary selection, 95% intervals from 2000 event draws",
          ["Group","Control",*ARMS[2:]],([label,ref,*[" to ".join(f"{x:+.7f}" for x in d["pooled"][k]["ci_"+ref]) for k in ARMS[2:]]]
          for label,d in zip("AB",groups) for ref in ARMS[:2]))
    cv = read("cv","cv")
    table("Held events",["Policy","Metric",*ARMS],
          ([p,m,*[format(cv[p][k][m],".6f" if m in ("ap","macro") else "d") if k in cv[p] else "-" for k in ARMS]]
           for p in ["pooled","ap_only"] for m in ["ap","macro","hits","far_hits"]))
    print("\nMacro weights the folds equally. Pooled AP ranks scores from separately trained models together and is sensitive to score offsets.")
    t = json.loads((ROOT/"training.json").read_text())
    rows = []
    for a in ARMS[1:]:
        runs = [t[f"seed_{i}"][a] for i in range(42,48)]
        best = [next(v for v in r["curve"] if v["step"]==r["selected"]) for r in runs]
        flagged = []
        for i,r in enumerate(runs,42):
            first,last = r["curve"][-2:]
            if last["train"]["ap"]>first["train"]["ap"] and last["val"]["ap"]<first["val"]["ap"]:
                flagged.append(str(i))
        rows.append([a,", ".join(flagged) or "none",sum(r["warning"] for r in runs),
                     sum(t[f"fold_{i}"][a]["warning"] for i in range(3)),
                     *[f"{mean(v[s]['ap'] for v in group):.6f}" for group in [best,[r["curve"][-1] for r in runs]] for s in ("train","val")],
                     sum(r.get("empty_batches",0) for r in runs) if a!="standard" else "-"])
    table("Individual mean AP and late divergence",["Arm","AP flags (seeds)","Any flag /6","Folds /3","Selected train","Selected val","Last train","Last val","Empty /4080"],rows)
    print("""
AP flags identify rising training AP with falling validation AP in the last interval. Any flag includes falling training BCE and rising validation BCE. BCE divergence alone is harder to interpret for pure ranking. Four checks provide limited resolution and validation is used for selection.

Run python -m docs.wsts_h10, python -m docs.wsts_h10_eval and python -m docs.wsts_h10_report with existing controls. [Training curves](../runs/wsts_h10/training.json) and [scores](../runs/wsts_h10/results/).""")


if __name__=="__main__":
    report()
