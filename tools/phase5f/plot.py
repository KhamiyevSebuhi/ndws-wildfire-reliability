"""Render Phase 5F validation figures from the verified summary."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    target = Path("results/phase5f")
    results = json.loads((target / "summary.json").read_text(encoding="utf-8"))
    rows = results["runs"]
    colors = ["#333333", "#0072B2", "#D55E00"]
    names = ["Scratch", "A1 Shared LR", "A2 Differential LR"]

    fig, panels = plt.subplots(1, 2, figsize=(8.8, 3.7), layout="constrained")
    for idx, (r, color) in enumerate(zip(rows, colors)):
        panels[0].plot([e["epoch"] for e in r["trajectory"]],
                       [e["val"]["auc_pr"] for e in r["trajectory"]], label=names[idx], color=color)
        panels[0].scatter(r["best_epoch"], r["overall"]["auc_pr"], color=color, s=22, zorder=3)
        panels[1].scatter(r["new_fire"]["auc_pr"], idx, color=color)
    panels[0].axhline(results["contextual_unet_ap"], color="#707070", linestyle=":", linewidth=.9,
                      label="Standard U-Net (seed 42)")
    panels[0].set(xlabel="Completed epoch (468 updates each)", ylabel="Overall average precision",
                  title="Validation AP through training")
    panels[0].legend(frameon=False, fontsize=8)
    panels[1].axvline(rows[0]["new_fire"]["auc_pr"], color="#707070", linewidth=.8)
    panels[1].set(yticks=range(len(names)), yticklabels=names, xlabel="Average precision", title="Validation new-fire AP")
    panels[1].invert_yaxis()
    fig.savefig(target / "validation_ap.pdf")
    plt.close(fig)

    fig, panels = plt.subplots(1, 3, figsize=(8.8, 3.4), layout="constrained")
    budgets = [.5, 1, 2]
    for ax, metric in zip(panels, ("precision", "recall", "f1")):
        for r, name, color in zip(rows, names, colors):
            ax.plot(budgets, [r["alert_budgets"][str(b / 100)][metric] for b in budgets],
                    color=color, label=name, marker="o", markersize=4)
        ax.set(xticks=budgets, xlabel="Valid pixels alerted (%)", ylabel=metric.upper() if metric == "f1" else metric.title())
        ax.grid(axis="y", alpha=.2)
    panels[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Validation metrics at matched alert budgets")
    fig.savefig(target / "validation_budgets.pdf")
    plt.close(fig)

    fig, panels = plt.subplots(1, 2, figsize=(8.8, 3.5), layout="constrained")
    edges = np.asarray(results["histogram_edges"])
    for ax, group in zip(panels, ("negative", "positive")):
        for r, name, color in zip(rows, names, colors):
            distribution = r["score_distributions"][group]
            counts = np.asarray(distribution["histogram_counts"]) / distribution["count"]
            ax.stairs(counts, edges, baseline=None, color=color, label=name)
        ax.axvline(.5, linestyle=":", color="#707070", linewidth=.8)
        ax.set(xscale="log", xlabel="Fire score (log scale)", ylabel="Share per log-spaced bin",
               title=f"{group.title()} validation pixels")
    panels[0].legend(frameon=False, fontsize=8)
    fig.savefig(target / "validation_distributions.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
