"""Plot validation convergence and seed-paired SegFormer comparisons."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.phase5d.preflight import read_json

OUTPUT = Path("results/phase5g")
SEEDS = (42, 43, 44)
ARMS = ("Scratch", "Pretrained")
COLORS = ("#4A4A4A", "#0072B2")


def main():
    summary = read_json(OUTPUT / "summary.json")
    runs = {(row["seed"], row["arm"]): row for row in summary["runs"]}
    fig, panels = plt.subplots(1, 3, figsize=(9.3, 3.2), sharey=True, layout="constrained")
    for axis, seed in zip(panels, SEEDS):
        u = next(row for row in summary["contextual_references"] if row["model"] == "Standard U-Net" and row["seed"] == seed)
        axis.axhline(u["overall_ap"], color="#777777", linestyle=":", linewidth=.9, label="Standard U-Net")
        for arm, color in zip(ARMS, COLORS):
            r = runs[seed, arm]
            t = r["trajectory"]
            axis.plot([e["epoch"] for e in t], [e["val"]["auc_pr"] for e in t], color=color, label=arm)
            axis.scatter(r["best_epoch"], r["overall"]["auc_pr"], color=color, s=22, zorder=3)
        axis.set(xlabel="Epoch (468 updates each)", title=f"Seed {seed}")
    panels[0].set_ylabel("Overall average precision")
    panels[0].legend(frameon=False, fontsize=7)
    fig.suptitle("SegFormer validation AP trajectories at three paired seeds")
    fig.savefig(OUTPUT / "validation_convergence.pdf")
    plt.close(fig)

    fig, panels = plt.subplots(1, 3, figsize=(9, 3.1), layout="constrained")
    metrics = [
        ("Overall AP", lambda row: row["overall"]["auc_pr"]),
        ("New-fire AP", lambda row: row["new_fire"]["auc_pr"]),
        ("Recall at 1% alerts", lambda row: row["alert_budgets"]["0.01"]["recall"]),
    ]
    markers = ("o", "s", "^")
    for axis, (name, metric) in zip(panels, metrics):
        for seed, marker in zip(SEEDS, markers):
            values = [metric(runs[seed, arm]) for arm in ARMS]
            axis.plot([0, 1], values, color="#a0a0a0", linewidth=1, label=f"Seed {seed}", marker=marker)
            axis.scatter([0, 1], values, color=COLORS, marker=marker, zorder=3)
        axis.set(xticks=[0, 1], xticklabels=ARMS, ylabel=name, xlim=(-.2, 1.2))
    panels[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Paired validation results from AP-selected checkpoints")
    fig.savefig(OUTPUT / "validation_paired.pdf")
    plt.close(fig)

    fig, panels = plt.subplots(1, 3, figsize=(9.3, 3.25), layout="constrained")
    fractions = ["0.005", "0.01", "0.02"]
    x = [.5, 1, 2]
    for axis, key in zip(panels, ("precision", "recall", "f1")):
        for arm, color in zip(ARMS, COLORS):
            data = np.array([[runs[seed, arm]["alert_budgets"][fraction][key] for fraction in fractions]
                             for seed in SEEDS])
            for seed_scores in data:
                axis.plot(x, seed_scores, color=color, alpha=.22, linewidth=.8)
            axis.errorbar(x, data.mean(axis=0), yerr=data.std(axis=0, ddof=1), color=color, fmt="o-",
                          markersize=4, capsize=3, label=arm)
        axis.set(xlabel="Valid pixels alerted (%)", ylabel=key.upper() if key == "f1" else key.title(), xticks=x)
    panels[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Validation alert budgets, mean and sample SD across three seeds")
    fig.savefig(OUTPUT / "validation_budgets.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
