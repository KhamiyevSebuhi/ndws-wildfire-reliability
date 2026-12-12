"""Render the Phase 6A validation figures and IEEE tables from consolidated records."""
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools.phase5d.preflight import read_json

OUT = Path("results/phase6a")
FIGURES = Path("report/figures/phase6a")
TABLES = Path("report/tables")
MODELS = (
    ("Standard U-Net", "U-Net"),
    ("ResNet18 U-Net scratch", "ResNet scratch"),
    ("ResNet18 U-Net ImageNet full", "ResNet ImageNet"),
    ("ResNet18 U-Net ImageNet frozen", "ResNet frozen"),
    ("SegFormer-B0 scratch", "SegFormer scratch"),
    ("SegFormer-B0 ImageNet shared LR", "SegFormer ImageNet"),
)


def render_figures(runs, summary):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.axisbelow": True, "axes.titlepad": 8})
    labels = [short for _, short in MODELS]
    positions = list(range(len(MODELS)))
    fig, ax = plt.subplots(figsize=(3.45, 2.5), layout="constrained")
    for i, (name, _) in enumerate(MODELS):
        points = [row["overall"]["auc_pr"] for row in runs if row["configuration"] == name]
        ax.errorbar(mean(points), i, xerr=stdev(points), color="#26456e", capsize=3, fmt="D", ms=3.5)
        for y, ap in zip((i - 0.14, i, i + 0.14), points, strict=True):
            ax.scatter(ap, y, facecolors="white", edgecolors="#247777", s=16, zorder=3)
    ax.set(yticks=positions, yticklabels=labels, xlabel="Validation average precision",
           xlim=(0.21, 0.327), title="Three-seed validation AP")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.22)
    fig.savefig(FIGURES / "validation_ap.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.45, 2.55), layout="constrained")
    for seed, marker, color in ((42, "o", "#493b82"), (43, "s", "#147875"), (44, "^", "#bd521f")):
        rows = [row for row in runs if row["seed"] == seed and row["category"] in ("A", "B")]
        ax.scatter([r["wall_seconds"] / 60 for r in rows], [r["overall"]["auc_pr"] for r in rows],
                   label=str(seed), marker=marker, color=color, s=16)
    offsets = ((12, -1), (28, 1), (28, -5), (28, -11), (-86, -7), (-98, 4))
    for (name, short), offset in zip(MODELS, offsets, strict=True):
        record = summary[name]
        ax.annotate(short, (record["wall_seconds"]["mean"] / 60, record["overall_ap"]["mean"]),
                    textcoords="offset points", xytext=offset, fontsize=6.5,
                    arrowprops={"arrowstyle": "-", "linewidth": .45, "color": ".4"})
    ax.set(xlabel="Training wall time (min)", ylabel="Validation AP", xlim=(2, 22),
           title="Validation AP versus training time")
    ax.legend(title="Seed", fontsize=6.5, title_fontsize=7, frameon=False, loc="lower left")
    ax.grid(alpha=.20)
    fig.savefig(FIGURES / "validation_ap_vs_training_time.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.45, 2.5), layout="constrained")
    for seed, style in ((42, "-"), (43, "--"), (44, ":")):
        for key, color in (("SegFormer-B0 ImageNet shared LR", "#147875"), ("SegFormer-B0 scratch", "#493b82")):
            row = next(r for r in runs if r["configuration"] == key and r["seed"] == seed)
            y = row["trajectory_ap"]
            ax.plot(range(1, len(y) + 1), y, style, color=color, lw=1.05,
                    label=("ImageNet" if "ImageNet" in key else "Scratch") if seed == 42 else None)
            best = row["best_epoch"]
            ax.scatter(best, y[best - 1], s=11, color=color, zorder=3)
    ax.set(xlabel="Completed training epoch", ylabel="Validation AP", xlim=(1, 31),
           title="SegFormer convergence by initialization")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=.20)
    fig.savefig(FIGURES / "validation_segformer_convergence.pdf")
    plt.close(fig)


def tex_table(filename, label, caption, spec, header, rows, wide=False):
    env = "table*" if wide else "table"
    content = [
        r"\begin{" + env + "}[t]", r"\centering", r"\caption{" + caption + "}", r"\label{" + label + "}",
        r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{" + spec + "}", r"\hline",
        " & ".join(header) + r" \\", r"\hline",
        *(" & ".join(row) + r" \\" for row in rows), r"\hline", r"\end{tabular}", r"\end{" + env + "}", "",
    ]
    (TABLES / filename).write_text("\n".join(content), encoding="utf-8")


def render_tables(summary, matched):
    def result(name, key, precision=3):
        item = summary[name][key]
        return f"${item['mean']:.{precision}f} \\pm {item['sample_sd']:.{precision}f}$"

    tex_table("ferid_final_validation.tex", "tab:ferid-final-validation",
              r"Validation performance for three seeds. Entries are mean $\pm$ sample SD. Recall at 1\% is a descriptive matched-budget result.",
              "lrrrr", ["Model", "AP", "New-fire AP", "F1 at 0.5", r"Recall at 1\%"],
              [(label, *(result(name, k) for k in ("overall_ap", "new_fire_ap", "fixed_f1", "budget_0.01_recall")))
               for name, label in MODELS], wide=True)
    tex_table("ferid_final_efficiency.tex", "tab:ferid-final-efficiency",
              r"Training efficiency across three seeds. Params are in millions (total/trainable). Time is mean $\pm$ sample SD; all other columns contain means. GPU and host peaks are in MiB.",
              "lrrrrrrrr", ["Model", "Params", "Steps", "Wall (s)", "Epoch (s)", "Train/total tiles/s", "GPU alloc.", "GPU res.", "Host"],
              [(label, f"{summary[name]['parameter_count']['mean']/1e6:.2f}/{summary[name]['trainable']['mean']/1e6:.2f}",
                f"{summary[name]['optimizer_updates']['mean']:.0f}", result(name, "wall_seconds", 0),
                f"{summary[name]['mean_epoch_seconds']['mean']:.1f}",
                f"{summary[name]['training_tiles_per_second']['mean']:.0f}/{summary[name]['end_to_end_tiles_per_second']['mean']:.0f}",
                *(f"{summary[name][k]['mean']:.0f}" for k in ("peak_gpu_allocated_mib", "peak_gpu_reserved_mib", "peak_host_working_set_mib")))
               for name, label in MODELS], wide=True)
    pairs = (
        ("U-Net bce_unweighted minus archived Focal", "BCE vs. Focal"),
        ("U-Net bce_pos3 minus archived Focal", "BCE 3:1 vs. Focal"),
        ("U-Net focal_pos3 minus archived Focal", "Focal 3:1 vs. Focal"),
        ("U-Net bce minus archived Focal", "BCE 90:1 vs. Focal"),
        ("SegFormer differential minus shared LR", "SegF. split vs. shared LR"),
        ("ResNet differential minus shared LR", "ResNet split vs. shared LR"),
        ("Hybrid minus full ResNet", "Hybrid vs. ResNet ImageNet"),
    )
    tex_table("ferid_final_screens.tex", "tab:ferid-final-screens",
              r"Single-seed validation screens. Deltas are candidate minus control. Recall is measured at a matched 1\% alert budget in percentage points.",
              "lrrr", ["Comparison", r"$\Delta$AP", r"$\Delta$NF AP", r"$\Delta$Rec."],
              [(short, f"{matched[name]['delta_overall_ap']['mean']:+.4f}",
                f"{matched[name]['delta_new_fire_ap']['mean']:+.4f}",
                f"{100 * matched[name]['delta_budget_0.01_recall']['mean']:+.2f}") for name, short in pairs])


if __name__ == "__main__":
    registry = read_json(OUT / "experiment_registry.json")
    summaries = read_json(OUT / "multiseed_summary.json")
    render_figures(registry["runs"], summaries)
    render_tables(summaries, read_json(OUT / "matched_summary.json"))
