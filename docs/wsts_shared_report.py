"""Summarize both seed groups without mixing independently scored maps."""
import json
from pathlib import Path
root=Path("runs/wsts_mtl_repeat")
out=root/"shared_replication"
models=("archive","14.1","shared")
def read(path):
    return json.loads(path.read_text())
lines=["# Shared repeat loss on seeds 45–47","",
"See the [original experiment](wsts_mtl_repeat.md). Only Shared was refit. All six training seeds use 566 windows, 680 updates, auxiliary BCE weight 0.05 and the same 2018 selection rule. Archived and H14.1 controls are matched by seed. Their group B scores were checked against cached predictions.",
"",
"AP-new uses distance >5 from current detections and no detection at the same pixel in the prior four days. Far AP applies the stricter >15 condition. A and B average sigmoid scores before computing AP. The two-group mean averages the two AP values. It is not a single six-model forecast. Years were previously examined, so these results assess training randomness on known events.",
""]
def table(headers,rows):
    lines.extend(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)])
    for row in rows:
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")
for name in ("2020","2023_remaining"):
    a,b=read(root/f"{name}.json"),read(out/f"{name}.json")
    lines.extend(["## "+name,""])
    rows=[]
    for tag,d in [(f"Seed {i}",b[f"seed_{i}"]) for i in (45,46,47)]+[("A 42–44",a["pooled"]),("B 45–47",b["pooled"])]:
        rows.append([tag,*[f"{d[k][m]:.7f}" for m in ("far_ap","ap") for k in models]])
    rows.append(["Mean A,B",*[f"{(a['pooled'][k][m]+b['pooled'][k][m])/2:.7f}" for m in ("far_ap","ap") for k in models]])
    table(["Run","Far base","Far H14.1","Far Shared","AP base","AP H14.1","AP Shared"],rows)
    lines.extend(["Hits within the global 1% budget and with matched distant alert counts. The latter uses the archive's >15 count within each group.",""])
    table(["Group","Model","Hits","Far hits","Far alerts","Matched far hits"],[
        [g,k,*[d["pooled"][k][m] for m in ("hits","far_hits","far_alerts","fixed_far_hits")]]
        for g,d in [("A",a),("B",b)] for k in models])
    lines.extend(["Group B paired 95% percentile intervals from 2,000 resamples of whole events. Differences are Shared minus control. Conditional on these fitted models, unadjusted for multiple comparisons.",""])
    table(["Contrast","Delta","Lower","Upper","Valid draws"],[[k,*[f"{x:+.7f}" for x in (v["delta"],*v["interval"])],v["finite"]] for k,v in b.items() if "_vs_" in k])
lines.extend(["## Overfitting screen","",
"Changes from step 510 to 680. Flag when training AP rises while validation AP falls, or training BCE falls while validation BCE rises. Both losses are the main weighted BCE. Four checkpoints give a limited screen. A decline in both APs is also worth checking.",""])
table(["Seed","Model","Selected","Train ΔAP","Val ΔAP","Train ΔBCE","Val ΔBCE","Flag"],
    [[key,k,r["selected"],*[f"{r['delta'][s+'_'+m]:+.6f}" for m in ("ap","loss") for s in ("train","val")],r["warning"]]
     for key,arms in read(out/"curves.json").items() for k,r in arms.items()])
lines.extend(["## Reproduction","","Use the saved reference checkpoints, WSTS caches and CUDA.","","~~~text",
"python -m docs.wsts_shared_repeat","python -m docs.wsts_shared_eval","python -m docs.wsts_shared_report","~~~",""])
Path("docs/wsts_shared_results.md").write_text("\n".join(lines),encoding="utf-8")
