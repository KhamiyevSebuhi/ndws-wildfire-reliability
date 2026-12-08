"""Plot the Phase 5D validation comparisons from the machine-readable summary."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    output = Path("results/phase5d")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    rows = summary["runs"]
    colors = ["#343434", "#0072B2", "#009E73", "#CC79A7", "#D55E00"]
    names = [row["arm"] for row in rows]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for index, (row, color) in enumerate(zip(rows, colors)):
        trajectory = row["trajectory"]
        ax[0].plot([epoch["epoch"] for epoch in trajectory],
                   [epoch["val"]["auc_pr"] for epoch in trajectory],
                   label=row["arm"], color=color)
        ax[0].scatter(row["best_epoch"], row["overall"]["auc_pr"], color=color, s=22, zorder=3)
        ax[1].scatter(row["new_fire"]["auc_pr"], index, color=color)
    ax[0].set(xlabel="Completed epoch (468 optimizer updates each)", ylabel="Overall average precision",
              title="Validation AP trajectories", xticks=[1, 5, 10, 15])
    ax[0].legend(frameon=False, ncol=2, fontsize=8)
    control_ap = rows[0]["new_fire"]["auc_pr"]
    ax[1].axvline(control_ap, color="#454545", linewidth=.8)
    ax[1].axvline(control_ap + summary["new_fire_ap_margin"], color="#454545", linestyle="--",
                  linewidth=.8, label="Prespecified guardrail")
    ax[1].set(xlabel="Average precision", title="Validation new-fire subset", yticks=range(len(names)),
              yticklabels=names)
    ax[1].invert_yaxis()
    ax[1].legend(frameon=False, fontsize=8)
    fig.savefig(output / "validation_ap.pdf")
    plt.close(fig)

    fig, panels = plt.subplots(1, 3, figsize=(9.3, 3.35), layout="constrained")
    percentages = [.5, 1, 2]
    for axis, metric in zip(panels, ("precision", "recall", "f1")):
        for row, color in zip(rows, colors):
            axis.plot(percentages, [row["alert_budgets"][str(p / 100)][metric] for p in percentages],
                      color=color, marker="o", markersize=4, label=row["arm"])
        axis.set(xlabel="Share of valid pixels alerted (%)", ylabel=metric.capitalize(), xticks=percentages)
        axis.grid(axis="y", alpha=.2)
    panels[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Validation matched alert budgets")
    fig.savefig(output / "validation_budgets.pdf")
    plt.close(fig)

    fig, panels = plt.subplots(1, 2, figsize=(8.8, 3.6), sharex=True, layout="constrained")
    edges = np.array(summary["score_histogram_edges"])
    for axis, group in zip(panels, ("negative", "positive")):
        for row, color in zip(rows, colors):
            dist = row["score_distributions"][group]
            values = np.asarray(dist["histogram_counts"]) / dist["count"]
            axis.stairs(values, edges, color=color, label=row["arm"], linewidth=1.1, baseline=None)
        axis.axvline(.5, color="#454545", linestyle=":", linewidth=.9)
        axis.set(xscale="log", xlabel="Fire score (log scale)", ylabel="Share per log-spaced bin",
                 title=f"{group.capitalize()} validation pixels")
    panels[1].legend(frameon=False, fontsize=8)
    fig.savefig(output / "validation_score_distributions.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
