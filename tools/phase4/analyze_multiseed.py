"""Summarize the 15 official runs and plot validation-only results."""
import csv
import hashlib
import json
import statistics
from pathlib import Path

from .compare import METRICS, MODELS


RESULTS = Path("results")
SEEDS = (42, 43, 44)
PAIRS = (("A", "B"), ("D", "C"), ("E", "D"))
RESOURCES = ("best_epoch", "epochs", "updates", "wall_seconds", "mean_epoch_seconds",
             "training_tiles_s", "end_to_end_tiles_s", "peak_gpu_allocated_mib",
             "peak_gpu_reserved_mib", "peak_host_working_set_mib")
FIELDS = (*METRICS, *RESOURCES, "parameters", "trainable")
PAIR_FIELDS = ("auc_pr", "f1", "recall", "best_epoch", "mean_epoch_seconds",
               "wall_seconds", "peak_gpu_allocated_mib", "peak_gpu_reserved_mib")
LABELS = {"A": "U-Net", "B": "SegFormer-B0", "C": "ResNet scratch",
          "D": "ResNet ImageNet full", "E": "ResNet ImageNet frozen"}
COLORS = ("#2166ac", "#b2182b", "#00846a", "#795aa0", "#aa541e")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe(values):
    return dict(mean=statistics.mean(values), sample_sd=statistics.stdev(values),
                median=statistics.median(values), minimum=min(values), maximum=max(values))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_runs(preflight):
    existing = read_json(RESULTS / "phase4_seed42_comparison.json")
    init = {(r["model"], r["seed"]): r for r in preflight["runs"]}
    registry = [json.loads(line) for line in Path("runs/experiment_registry.jsonl").read_text().splitlines()]
    runs = {}
    histories = {}
    for base in existing["models"]:
        letter = base["experiment"]
        for seed in SEEDS:
            run_id = base["run_id"].removesuffix("42") + str(seed)
            folder = Path("runs", run_id)
            metrics = read_json(folder / "metrics.json")
            proof = read_json(folder / "verification.json")
            provenance = read_json(folder / "provenance.json")
            assert [r for r in registry if r["run_id"] == run_id] == [provenance]
            assert provenance["dataset_fingerprint"] == preflight["dataset_fingerprint"]
            assert provenance["architecture"] == base["architecture"] and provenance["seed"] == seed
            assert provenance["validation_scope"] == "full" and provenance["kind"] == "official"
            assert provenance["status"] == "completed" and not provenance["tracked_code_dirty"]
            assert metrics["val"] == provenance["validation"] == proof["float32_evaluation"]
            assert proof["verified"] and proof["exact_match_to_reexported_best_checkpoint"]
            assert proof["prediction_dtype"] == "float16" and proof["prediction_shape"] == [1877, 64, 64]
            assert metrics["selected_threshold"] == .5 and metrics["amp_bf16"] is False
            for name, expected in proof["sha256"].items():
                with (folder / name).open("rb") as stream:
                    assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, (folder, name)
            if seed != 42:
                init_record = init[letter, seed]
                assert init_record["run_dir"] == folder.as_posix()
                for line in (folder / "epoch_telemetry.jsonl").read_text().splitlines():
                    row = json.loads(line)
                    expected = preflight["expected_train_order"][str(seed)][row["epoch"] - 1]
                    assert row["train_order_samples"] == 14976 and row["train_order_sha256"] == expected
                if letter == "E":
                    assert proof["frozen_parameters_and_buffers_verified"] == 54
                    assert proof["optimizer_parameter_count_verified"] == 59
            durations = proof["timing"]
            runs[letter, seed] = dict(
                model=letter, name=base["model"], seed=seed, run_id=run_id,
                execution_position=init[letter, seed]["position"] if seed != 42 else "",
                parameters=base["parameters"], trainable=base["trainable"],
                **{k: metrics["val"][k] for k in METRICS},
                best_epoch=metrics["best_epoch"], epochs=provenance["epochs_completed"],
                updates=provenance["optimizer_steps"], wall_seconds=provenance["runtime_seconds"],
                mean_epoch_seconds=durations["mean_epoch_seconds"],
                training_tiles_s=durations["training_loop_tiles_s"],
                end_to_end_tiles_s=durations["end_to_end_tiles_s"],
                peak_gpu_allocated_mib=provenance["peak_allocated_gpu_mib"],
                peak_gpu_reserved_mib=provenance["peak_reserved_gpu_mib"],
                peak_host_working_set_mib=provenance["host_peak_working_set_mib"],
                quantization_delta_ap=proof["float16_export_evaluation"]["auc_pr"] - metrics["val"]["auc_pr"],
                quantization_delta_f1=proof["float16_export_evaluation"]["f1"] - metrics["val"]["f1"],
                dataset_fingerprint=provenance["dataset_fingerprint"],
                config_fingerprint=provenance["config_fingerprint"], code_commit=provenance["code_commit"],
                checkpoint=(folder / "best.pt").as_posix(), predictions=(folder / "val_pred.npy").as_posix(),
                verification=(folder / "verification.json").as_posix(),
                metrics=(folder / "metrics.json").as_posix(),
            )
            histories[letter, seed] = metrics["history"]
    assert len(runs) == 15
    return runs, histories, existing["baseline"]


def figures(runs, histories, paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": .22})
    output = Path("report/figures/phase4_multiseed")
    output.mkdir(parents=True, exist_ok=True)
    ids = list(LABELS)
    markers = ("o", "s", "^")

    def save(fig, filename):
        fig.savefig(output / f"{filename}.pdf", bbox_inches="tight")
        plt.close(fig)

    for metric, title, y_label in (
        ("auc_pr", "Validation average precision by model and seed", "Average precision"),
        ("recall", "Validation recall at the fixed 0.5 threshold", "Recall (symmetric log scale)"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.1), layout="constrained")
        for i, key in enumerate(ids):
            values = [runs[key, seed][metric] for seed in SEEDS]
            for j, (seed, value) in enumerate(zip(SEEDS, values)):
                ax.scatter(i + (j - 1) * .12, value, color=COLORS[i], marker=markers[j],
                           label=str(seed) if i == 0 else None, zorder=3)
            if metric == "auc_pr":
                stats = describe(values)
                ax.errorbar(i, stats["mean"], yerr=stats["sample_sd"], fmt="_", color="#242424",
                            capsize=5, label="Mean ± sample SD" if i == 0 else None)
        if metric == "recall":
            ax.set_yscale("symlog", linthresh=1e-5)
            ax.set_ylim(bottom=-.000001)
        ax.set_xticks(range(5), [LABELS[k] for k in ids], rotation=12, ha="right")
        ax.set_ylabel(y_label)
        ax.set_title(title)
        ax.legend(frameon=False)
        save(fig, "ap_observations" if metric == "auc_pr" else "recall_at_05")

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharex=True, layout="constrained")
    for ax, (x, y) in zip(axes, PAIRS):
        rows = [r for r in paired if r["contrast"] == f"{x}-{y}"]
        ax.axhline(0, color=".4", linewidth=.8)
        ax.plot(SEEDS, [r["auc_pr"] for r in rows], marker="o", color="#2166ac")
        ax.set(title=f"{x} − {y}", xlabel="Seed", xticks=SEEDS)
    axes[0].set_ylabel("Paired AP difference")
    fig.suptitle("Validation AP differences within each matched seed")
    save(fig, "paired_ap")

    fig, axes = plt.subplots(2, 3, figsize=(10, 5.7), sharex=True, sharey=True, layout="constrained")
    for i, (ax, key) in enumerate(zip(axes.flat, ids)):
        for j, seed in enumerate(SEEDS):
            rows = histories[key, seed]
            x = [r["epoch"] for r in rows]
            y = [r["val"]["auc_pr"] for r in rows]
            ax.plot(x, y, color=COLORS[j], label=str(seed))
            best = runs[key, seed]["best_epoch"]
            ax.scatter(best, y[best - 1], color=COLORS[j], marker=markers[j], s=20)
        ax.set(title=LABELS[key], xlabel="Completed epoch", ylabel="Validation AP", xlim=(1, 30))
        if i == 0:
            ax.legend(frameon=False, fontsize=8)
    axes.flat[-1].set_visible(False)
    fig.suptitle("Validation convergence by seed (markers denote selected checkpoints)")
    save(fig, "convergence")

    for field, scale, label, filename in (
        ("wall_seconds", 60, "Training wall time (min)", "ap_vs_time"),
        ("parameters", 1e6, "Total parameters (millions)", "ap_vs_parameters"),
    ):
        fig, ax = plt.subplots(figsize=(7.1, 4.0), layout="constrained")
        for i, key in enumerate(ids):
            for j, seed in enumerate(SEEDS):
                row = runs[key, seed]
                ax.scatter(row[field] / scale, row["auc_pr"], color=COLORS[i], marker=markers[j],
                           label=LABELS[key] if j == 0 else None)
        ax.set(xlabel=label, ylabel="Validation AP", title=f"Validation AP versus {label.split(' (')[0].lower()}")
        ax.legend(frameon=False, fontsize=8)
        save(fig, filename)


def main():
    preflight = read_json(RESULTS / "phase4_multiseed_initialization.json")
    runs, histories, baseline = read_runs(preflight)
    aggregates = []
    paired = []
    pair_summary = []
    for model, _, _ in MODELS:
        for metric in FIELDS:
            aggregates.append(dict(model=model, metric=metric,
                                   **describe([runs[model, seed][metric] for seed in SEEDS])))
    for left, right in PAIRS:
        contrast = f"{left}-{right}"
        rows = [dict(contrast=contrast, seed=seed, **{
            metric: runs[left, seed][metric] - runs[right, seed][metric] for metric in PAIR_FIELDS
        }) for seed in SEEDS]
        paired.extend(rows)
        values = [row["auc_pr"] for row in rows]
        pair_summary.append({
            "contrast": contrast, "left_favored": sum(v > 0 for v in values),
            "right_favored": sum(v < 0 for v in values), "ties": sum(v == 0 for v in values),
            "metrics": {m: describe([row[m] for row in rows]) for m in PAIR_FIELDS},
        })

    write_csv(RESULTS / "phase4_multiseed_runs.csv", list(runs.values()))
    write_csv(RESULTS / "phase4_multiseed_summary.csv", aggregates)
    write_csv(RESULTS / "phase4_paired_differences.csv", paired)
    convergence = {}
    for key in LABELS:
        convergence[key] = {
            "best_epochs": [runs[key, seed]["best_epoch"] for seed in SEEDS],
            "completed_epochs": [runs[key, seed]["epochs"] for seed in SEEDS],
            "at_cap": sum(runs[key, seed]["epochs"] == 30 for seed in SEEDS),
            "active_runs_at_epoch": {
                epoch: sum(len(histories[key, seed]) >= epoch for seed in SEEDS) for epoch in range(1, 31)},
        }
    result = dict(seeds=SEEDS, scope="official validation only", baseline=baseline,
                  dataset_fingerprint=preflight["dataset_fingerprint"], runs=list(runs.values()),
                  summary=aggregates, paired=paired, paired_summary=pair_summary, convergence=convergence)
    (RESULTS / "phase4_multiseed_summary.json").write_bytes((json.dumps(result, indent=2) + "\n").encode())
    figures(runs, histories, paired)


if __name__ == "__main__":
    main()
