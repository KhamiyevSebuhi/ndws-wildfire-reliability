"""Create the metric tables for the repeat detection experiment."""
import json
from pathlib import Path
import numpy as np
root=Path("runs/wsts_mtl_repeat")
models=("archive","14.1","shared","dual")
results={k:json.loads((root/f"{k}.json").read_text()) for k in ("cv","2023_remaining","2020")}
lines=[]
def table(header,rows):
    lines.append("| "+" | ".join(header)+" |")
    lines.append("|"+"---|"*len(header))
    for row in rows:
        lines.append("| "+" | ".join(str(v) for v in row)+" |")
    lines.append("")

for name,d in results.items():
    lines.append(f"## {name}\n")
    keys=[k for k in d if k.startswith(("fold_","seed_"))]
    table(["AP-new",*models],[[key,*[f"{d[key][arm]['ap']:.6f}" for arm in models]] for key in keys]+
          [["Equal mean",*[f"{d['mean'][arm]:.6f}" for arm in models]]])
    rows=[]
    for arm in models:
        r=d["pooled"][arm]
        rows.append([arm,f"{r['ap']:.6f}",f"{r['far_ap']:.6f}",r["hits"],r["far_hits"],r["fixed_far_hits"],
                     f"{d['repeat'][arm]:.4f}" if arm in ("shared","dual") else "—"])
    table(["Model","Pooled AP-new","AP >15","Hits at 1%","Hits >15","Matched >15 hits","Repeat AP"],rows)
    table(["Pooled difference","Lower 95%","Upper 95%"],[[k,*[f"{n:+.6f}" for n in v]] for k,v in d.items() if "_vs_" in k])
lines.append("## Late training divergence\n")
rows=[]
for name in ("cv","2023_remaining"):
    d=results[name]
    for arm in models[1:]:
        for k in d:
            if not k.startswith(("fold_","seed_")):
                continue
            r=d[k][arm]
            a,b=r["curve"][-2:]
            delta=[b[s][m]-a[s][m] for m in ("ap","loss") for s in ("train","val")]
            warn=(delta[0]>0 and delta[1]<0) or (delta[2]<0 and delta[3]>0)
            assert warn==r["warning"]
            rows.append([arm,k,r["selected"],*[f"{v:+.6f}" for v in delta],"yes" if warn else "no"])
table(["Model","Run","Selected","Train ΔAP","Val ΔAP","Train ΔBCE","Val ΔBCE","Flag"],rows)
Path("docs/wsts_mtl_tables.md").write_text("\n".join(lines),encoding="utf8")
