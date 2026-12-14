"""Compact validation panels with the same axes for both populations."""

import numpy as np


def plot(out, tables, record):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    ink, teal, orange, muted = "#19324A", "#067A7B", "#B34C21", "#516679"
    names = {"logreg_nbr": "Logistic regression with 3×3 context",
             "logreg": "Pixelwise logistic regression"}
    for name, source in record["runs"].items():
        if name == "persistence":
            continue  # Only a single non-trivial operating point.
        fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.6))
        fig.subplots_adjust(top=.76, bottom=.17, left=.082, right=.967, wspace=.32, hspace=.69)
        fig.text(.045, .93, names.get(name, name.replace("_", " ")),
                 color=ink, fontsize=16, weight="bold")
        fig.text(.045, .878, f"NDWS validation  ·  {record['fit_tiles']:,} tiles for threshold selection"
                 f"  ·  {record['assessment_tiles']:,} for assessment  ·  {source['dtype']} scores",
                 color=muted, fontsize=11)
        for i, (area, label) in enumerate([("overall", "All observed pixels"),
                                            ("new_fire", "No fire observed today")]):
            def rows(key):
                return [r for r in tables[key] if r["run_id"] == name and r["population"] == area]

            point = next(r for r in rows("summary") if r["policy"] == "fit_f1")
            t = point["threshold"]
            bins = [r for r in rows("bins") if r["pixels"] > 0]
            curve = rows("curves")
            rel, pr, trade = axes[i]
            for ax in axes[i]:
                ax.spines[:].set_visible(False)
                ax.tick_params(length=0, pad=5, colors=muted, labelsize=9)
                ax.grid(color="#DFE7EB", linewidth=.8)
                ax.set_axisbelow(True)
                ax.set(xlim=(-.015, 1.015), ylim=(-.025, 1.025))
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.set_yticks([0, .25, .5, .75, 1])
            y = .811 if i == 0 else .439
            fig.text(.045, y, label, fontsize=12, weight="bold", color=ink)
            fig.text(.271, y, f"{point['pixels']:,} pixels   /   {point['fire_rate']:.2%} fire"
                     f"   /   ECE {point['ece']:.4f}   /   Brier {point['brier']:.4f}"
                     f"   /   AP {point['ap']:.4f}", fontsize=10.5, color=muted)
            rel.plot([0, 1], [0, 1], "--", color=muted, lw=1.1)
            rel.scatter([r["mean_score"] for r in bins], [r["fire_rate"] for r in bins],
                        s=[12 + 13 * np.log10(r["pixels"]) for r in bins],
                        color=teal, edgecolor="white", linewidth=.6, zorder=3)
            rel.set(xlabel="Mean predicted probability", ylabel="Observed fire rate")
            pr.plot([r["recall"] for r in curve if r["tp"] + r["fp"]],
                    [r["precision"] for r in curve if r["tp"] + r["fp"]], color=teal, lw=1.8)
            pr.axhline(point["fire_rate"], ls="--", lw=1, color=muted)
            if point["tp"] + point["fp"]:
                pr.scatter(point["recall"], point["precision"], color=orange, zorder=3)
            else:
                pr.text(.08, .75, "No alerts at selected threshold", color=orange,
                        fontsize=9, transform=pr.transAxes)
            pr.set(xlabel="Recall", ylabel="Precision")
            trade.set_xscale("log")
            trade.set_xlim(min(.001, max(t / 2, .00001)), 1.05)
            for key, color in [("f1", teal), ("recall", orange)]:
                trade.plot([r["threshold"] for r in curve[1:]],
                           [r[key] for r in curve[1:]], color=color, lw=1.9)
            trade.axvline(t, ls="--", lw=1.3, color=ink)
            trade.set(xlabel=f"Threshold   ·   selected {t:.4f}", ylabel="F1 and recall")
        handles = [Line2D([], [], color=c, label=k, lw=2) for c, k in [(teal, "F1"), (orange, "Recall")]]
        fig.legend(handles=handles, frameon=False, loc="upper right", ncol=2,
                   bbox_to_anchor=(.98, .968))
        fig.text(.045, .054, "Dot size reflects log bin count.     Orange on the PR curve marks the selected"
                 " threshold.     Both rows use the same threshold.",
                 fontsize=10, color=muted)
        fig.savefig(out / f"{name}.png", dpi=150, facecolor="white")
        plt.close(fig)
