"""Generate Phase 6C publication figures and exact Pareto memberships."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from tools.phase6c.benchmark import ROOT, read_json, write_json

FIGURES = Path("report/figures/phase6c")
LABELS = {
    "Standard U-Net": ("Standard U-Net", "#176157", "o"),
    "ResNet18 U-Net scratch": ("ResNet scratch", "#225887", "s"),
    "ResNet18 U-Net ImageNet full": ("ResNet ImageNet", "#225887", "^"),
    "ResNet18 U-Net ImageNet frozen": ("ResNet frozen", "#225887", "v"),
    "SegFormer-B0 scratch": ("SegFormer scratch", "#893f86", "D"),
    "SegFormer-B0 ImageNet shared LR": ("SegFormer ImageNet", "#893f86", "P"),
    "Independent hybrid": ("Hybrid (one seed)", "#a44d0f", "X"),
}
OBJECTIVES = (
    ("latency", 1, "median_ms", "Batch-1 median latency (ms)", False, 1),
    ("memory", 32, "peak_allocated_mib", "Batch-32 peak allocated GPU (MiB)", False, 1),
    ("parameters", 1, "parameters", "Parameters (millions)", False, 1e6),
    ("throughput", 32, "tiles_per_second", "Batch-32 throughput (tiles/s)", True, 1),
)


def select(rows, name, batch):
    return next(row for row in rows if row["configuration"] == name and row["batch"] == batch)


def legend():
    return [Line2D([], [], marker=marker, color=color, label=label, markersize=4, linewidth=1)
            for label, color, marker in LABELS.values()]


def scaling(rows, dest):
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.35), layout="constrained")
    batches = [1, 8, 16, 32]
    for name, (_, color, marker) in LABELS.items():
        cells = [select(rows, name, batch) for batch in batches]
        axes[0].plot(batches, [row["median_ms"] for row in cells], marker=marker, color=color,
                     linewidth=1, markersize=4)
        axes[1].plot(batches, [row["tiles_per_second"] for row in cells], marker=marker, color=color,
                     linewidth=1, markersize=4)
    for ax, label in zip(axes, ("Median device latency (ms)", "Throughput (tiles/s)"), strict=True):
        ax.set(xlabel="Batch size (tiles)", ylabel=label, xticks=batches)
        ax.grid(alpha=.2)
    fig.legend(handles=legend(), loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("FP32 inference on RTX 5060 Laptop GPU")
    fig.savefig(dest / "gpu_latency_throughput.pdf")
    plt.close(fig)


def pareto(rows, dest):
    fig, axes = plt.subplots(2, 2, figsize=(7.05, 5.4), layout="constrained", sharey=True)
    membership = {}
    for ax, (name, batch, metric, label, maximize, divisor) in zip(axes.flat, OBJECTIVES, strict=True):
        records = [select(rows, config, batch) for config in LABELS]

        def priority(item):
            return item[metric] if maximize else -item[metric]

        def dominates(other, base):
            return (other["validation_ap"] >= base["validation_ap"] and priority(other) >= priority(base)
                    and (other["validation_ap"] > base["validation_ap"] or priority(other) > priority(base)))

        frontier = [base for base in records if not any(dominates(other, base) for other in records)]
        ordered = sorted({(row[metric] / divisor, row["validation_ap"]) for row in frontier})
        ax.plot([x for x, _ in ordered], [y for _, y in ordered], color=".55", linestyle="--", linewidth=.8,
                zorder=1)
        for row in records:
            _, color, marker = LABELS[row["configuration"]]
            x, y = row[metric] / divisor, row["validation_ap"]
            if row in frontier:
                ax.scatter(x, y, s=80, facecolors="none", edgecolors=".3", linewidth=.65, zorder=2)
            ax.scatter(x, y, marker=marker, color=color, s=27, zorder=3)
        ax.set(xlabel=label, ylabel="Validation AP")
        ax.grid(alpha=.2)
        membership[name] = dict(batch=batch, metric=metric, objective="maximize" if maximize else "minimize",
                                nondominated=[row["configuration"] for row in frontier],
                                points=[dict(configuration=row["configuration"], value=row[metric],
                                             validation_ap=row["validation_ap"], ap_seeds=row["ap_seeds"])
                                        for row in records])
    fig.legend(handles=legend(), loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Validation ranking and FP32 inference cost (ring = nondominated)")
    fig.savefig(dest / "inference_pareto.pdf")
    plt.close(fig)
    return membership


def ieee_table(gpu, cpu, path):
    lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Seed-42 FP32 inference on the RTX 5060 Laptop GPU and Ryzen 9 8940HX. "
        r"Latency is median batch-forward time. GPU memory is the batch-32 peak allocated/reserved. "
        r"AP is validation mean over three seeds except the one-seed hybrid.}",
        r"\label{tab:ferid-inference}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrrr}", r"\hline",
        r"Model & Val. AP & Params (M) & GPU B1 (ms) & GPU B32 (ms/tiles s$^{-1}$) & "
        r"GPU MiB & CPU B1 (ms) & CPU B8 (ms) \\", r"\hline",
    ]
    for name, (label, _, _) in LABELS.items():
        low = select(gpu, name, 1)
        high = select(gpu, name, 32)
        cpu_one = select(cpu, name, 1)
        cpu_eight = select(cpu, name, 8)
        lines.append(
            f"{label} & {low['validation_ap']:.3f} & {low['parameters']/1e6:.2f} & "
            f"{low['median_ms']:.2f} & {high['median_ms']:.2f}/{high['tiles_per_second']:.0f} & "
            f"{high['peak_allocated_mib']:.1f}/{high['peak_reserved_mib']:.0f} & "
            f"{cpu_one['median_ms']:.2f} & {cpu_eight['median_ms']:.2f}" + r" \\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--table", type=Path, default=Path("report/tables/ferid_final_inference.tex"))
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    summary = read_json(args.results / "summary.json")
    rows = [r for r in summary if (r["device"], r["precision"], r["interval"]) == ("cuda", "fp32", "forward")]
    cpu = [r for r in summary if (r["device"], r["precision"], r["interval"]) == ("cpu", "fp32", "forward")]
    assert len(rows) == 28 and all(r["n"] == 192 for r in rows)
    assert len(cpu) == 14 and all(r["n"] == 45 for r in cpu)
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    scaling(rows, args.figures)
    write_json(args.results / "pareto.json", pareto(rows, args.figures))
    ieee_table(rows, cpu, args.table)


if __name__ == "__main__":
    main()
