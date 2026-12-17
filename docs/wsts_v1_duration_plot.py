"""Plot matched curves and quantify validation event sensitivity."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .wsts_v1_duration import OUT, SEEDS, CHECKS, CANDIDATES, load, DATA, WIND, prepare
from .wsts_risk_bootstrap import resample


def plot(report):
    rows = list(report["seed_curves"].values())
    steps = list(CHECKS)
    fig, axes = plt.subplots(1,3,figsize=(14,4.6),layout="constrained")
    colors = {"train":"#1c577b","val":"#b7441e","ensemble":"#007665"}
    labels = {"train":"Təlim","val":"Validasiya","ensemble":"Validasiya ansamblı"}
    for ax, metric, title in zip(axes,["loss","ap","all_new"],
                ["Çəkili BCE itkisi","Uzaq AP-new","Bütün yeni piksellərdə AP"]):
        for split in ("train","val","ensemble"):
            if split=="ensemble" and metric=="loss":
                continue
            means = [report["summary"][str(t)][split][metric] for t in steps]
            if split!="ensemble":
                values = np.array([[r[str(t)][split][metric] for t in steps] for r in rows])
                q = np.percentile(values,[25,75],axis=0)
                ax.fill_between(steps,*q,color=colors[split],alpha=.11)
            ax.plot(steps,means,label=labels[split],color=colors[split],lw=2,marker="o",ms=4,
                    linestyle="--" if split=="ensemble" else "-")
        ax.axvline(report["selected"],color="#75828a",lw=1,ls=":",zorder=-1)
        ax.set_xticks(steps)
        ax.set_xlabel("Təlim addımı")
        ax.set_title(title,loc="left",fontsize=13,fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.legend(frameon=False,fontsize=9)
    fig.suptitle("V1   /   6 seed üzrə orta göstəricilər     •     Kölgə 25–75-ci persentilləri göstərir",
                 fontsize=14,ha="left",x=.015)
    fig.savefig(OUT/"curves.png",dpi=150)
    plt.close(fig)


def sensitivity(report):
    val = load(DATA,(2018,),12,WIND)
    _,y,mask = prepare(val)
    groups,ids = np.unique(val[2],return_inverse=True)
    n = len(groups)
    draws = np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    bootstrap = {}
    for t in CANDIDATES:
        s = np.mean([np.load(OUT/f"seed_{i}"/f"val_{t}.npy") for i in SEEDS],axis=0,dtype=float)
        ap = resample(s,y,mask,ids,draws)
        np.testing.assert_allclose(ap[0],report["summary"][str(t)]["ensemble"]["ap"])
        bootstrap[t] = ap[1:]
    result = {}
    for t in CANDIDATES[1:]:
        delta = bootstrap[t]-bootstrap[680]
        result[t] = dict(interval=np.nanpercentile(delta,[2.5,97.5]).tolist(),undefined=int(np.isnan(delta).sum()))
    (OUT/"validation_bootstrap.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    info = json.loads((OUT/"summary.json").read_text())
    plot(info)
    sensitivity(info)
