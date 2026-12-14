"""Render Phase 5H validation comparisons from the replay summary."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.phase5d.preflight import read_json

OUTPUT = Path("results/phase5h")
COLORS = ("#4A4A4A", "#0072B2")
LABELS = ("ResNet18 U-Net", "Hybrid")


def main():
    data = read_json(OUTPUT / "summary.json")
    rows = data["runs"]
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.45), layout="constrained")
    axes[0].axhline(data["contextual"][0]["overall_ap"], color="#555555", linewidth=.8, linestyle=":",
                    label="Standard U-Net (context)")
    for i, (row, color, label) in enumerate(zip(rows, COLORS, LABELS)):
        axes[0].plot([e["epoch"] for e in row["trajectory"]],
                     [e["val"]["auc_pr"] for e in row["trajectory"]], color=color, label=label)
        axes[0].scatter(row["best_epoch"], row["overall"]["auc_pr"], color=color, zorder=3)
        axes[1].scatter(row["new_fire"]["auc_pr"], i, color=color)
    axes[0].set(xlabel="Completed epoch (468 updates each)", ylabel="Overall average precision",
                title="Validation AP trajectories", xticks=[1, 3, 5, 7, 9, 11])
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].axvline(rows[0]["new_fire"]["auc_pr"] - .01, color="#555555", linewidth=.8, linestyle="--",
                    label="New-fire guardrail")
    axes[1].set(yticks=[0, 1], yticklabels=LABELS, xlabel="Average precision", title="Validation new-fire AP")
    axes[1].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "validation_ap.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2), layout="constrained")
    for axis, key in zip(axes, ("precision", "recall", "f1")):
        for row, color, label in zip(rows, COLORS, LABELS):
            axis.plot([.5, 1, 2], [row["alert_budgets"][x][key] for x in ("0.005", "0.01", "0.02")],
                      color=color, marker="o", label=label)
        axis.set(xlabel="Valid validation pixels alerted (%)", ylabel=key.upper() if key == "f1" else key.title(),
                 xticks=[.5, 1, 2])
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "validation_budgets.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.45), sharex=True, layout="constrained")
    edges = np.asarray(data["histogram_edges"])
    for axis, group in zip(axes, ("negative", "positive")):
        for row, color, label in zip(rows, COLORS, LABELS):
            dist = row["score_distributions"][group]
            axis.stairs(np.asarray(dist["histogram_counts"]) / dist["count"], edges,
                        baseline=None, color=color, label=label)
        axis.axvline(.5, color="#555555", linestyle=":", linewidth=.9)
        axis.set(xscale="log", xlabel="Fire score (log scale)", ylabel="Share per log-spaced bin",
                 title=f"{group.capitalize()} validation pixels")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "validation_distributions.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
