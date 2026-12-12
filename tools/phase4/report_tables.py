"""Audit validation summaries and regenerate the IEEE table fragments."""
import csv
import json
import math
import statistics
from pathlib import Path


def read_csv(name):
    with Path("results", name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    data = json.loads(Path("results/phase4_multiseed_summary.json").read_text())
    rows = data["runs"]
    raw_csv = read_csv("phase4_multiseed_runs.csv")
    assert len(rows) == len(raw_csv) == 15
    by_key = {(r["model"], r["seed"]): r for r in rows}
    summaries = {(r["model"], r["metric"]): r for r in data["summary"]}
    assert len(by_key) == 15 and len(summaries) == 100
    for record, row in zip(raw_csv, rows):
        assert record.keys() == row.keys()
        for key, value in row.items():
            assert float(record[key]) == value if isinstance(value, (int, float)) else record[key] == str(value)
        origin = json.loads(Path(row["metrics"]).read_text())
        run_dir = Path(row["metrics"]).parent
        proof = json.loads((run_dir / "verification.json").read_text())
        provenance = json.loads((run_dir / "provenance.json").read_text())
        timing_fields = {"wall_seconds": provenance["runtime_seconds"],
                         "mean_epoch_seconds": proof["timing"]["mean_epoch_seconds"],
                         "training_tiles_s": proof["timing"]["training_loop_tiles_s"],
                         "end_to_end_tiles_s": proof["timing"]["end_to_end_tiles_s"],
                         "peak_gpu_allocated_mib": provenance["peak_allocated_gpu_mib"],
                         "peak_gpu_reserved_mib": provenance["peak_reserved_gpu_mib"],
                         "peak_host_working_set_mib": provenance["host_peak_working_set_mib"]}
        assert all(row[key] == value for key, value in timing_fields.items())
        for metric in ("auc_pr", "f1", "iou", "precision", "recall", "tp", "fp", "fn"):
            assert row[metric] == origin["val"][metric]
        assert row["updates"] == sum(epoch["optimizer_steps"] for epoch in origin["history"])
        assert row["epochs"] == len(origin["history"])
        assert max(origin["history"], key=lambda e: e["val"]["auc_pr"])["epoch"] == row["best_epoch"]
        assert (row["epochs"] == 30 if row["model"] == "B" else row["epochs"] - row["best_epoch"] == 6)
        assert row["auc_pr"] > .1033 and row["f1"] < .2175
    for entry in read_csv("phase4_multiseed_summary.csv"):
        key = entry["model"], entry["metric"]
        values = [by_key[key[0], seed][key[1]] for seed in (42, 43, 44)]
        expected = (statistics.mean(values), statistics.stdev(values),
                    statistics.median(values), min(values), max(values))
        for field, value in zip(("mean", "sample_sd", "median", "minimum", "maximum"), expected):
            assert math.isclose(float(entry[field]), value, rel_tol=1e-14, abs_tol=1e-14)
            assert math.isclose(summaries[key][field], value, rel_tol=1e-14, abs_tol=1e-14)
    assert len(data["paired"]) == 9
    for entry, original in zip(read_csv("phase4_paired_differences.csv"), data["paired"]):
        contrast, seed = entry["contrast"], int(entry["seed"])
        first, second = contrast.split("-")
        assert original["contrast"] == contrast and original["seed"] == seed
        for metric in set(entry) - {"contrast", "seed"}:
            diff = by_key[first, seed][metric] - by_key[second, seed][metric]
            assert float(entry[metric]) == original[metric] == diff
    for summary in data["paired_summary"]:
        related = [row for row in data["paired"] if row["contrast"] == summary["contrast"]]
        assert len(related) == 3
        for field, reported in summary["metrics"].items():
            values = [r[field] for r in related]
            expected = (statistics.mean(values), statistics.stdev(values),
                        statistics.median(values), min(values), max(values))
            for key, value in zip(("mean", "sample_sd", "median", "minimum", "maximum"), expected):
                assert reported[key] == value

    def msd(model, metric, digits):
        s = summaries[model, metric]
        return "$" + f'{s["mean"]:.{digits}f}' + r"\pm " + f'{s["sample_sd"]:.{digits}f}' + "$"

    def mean(model, metric):
        return summaries[model, metric]["mean"]

    methods = ("Standard U-Net", "SegFormer-B0", "ResNet18 U-Net scratch",
               "ResNet18 U-Net ImageNet full", "ResNet18 U-Net ImageNet frozen")
    tables = Path("report/tables")
    tables.mkdir(parents=True, exist_ok=True)
    results = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Validation performance at AP-selected checkpoints over seeds 42--44.",
        r"All metrics except AP use threshold 0.5. Values are mean $\pm$ sample SD ($n=3$).}",
        r"\label{tab:ferid-validation}", r"\small", r"\begin{tabular}{lccccc}", r"\hline",
        r"Model & AP & $F_1$ & IoU & Precision & Recall \\", r"\hline",
    ]
    efficiency = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Real-data training efficiency across three seeds. Wall time is mean",
        r"$\pm$ sample SD. Other entries are means of per-run values. GPU values are",
        r"allocator peaks; host is peak process working set.}",
        r"\label{tab:ferid-efficiency}", r"\small", r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lrrrrrrrrr}", r"\hline",
        r"& \multicolumn{2}{c}{Parameters (M)} & & & & \multicolumn{2}{c}{Tiles/s} & & \\",
        r"Model & Total & Trainable & Wall (s) & Epoch (s) & Updates & Train & E2E & GPU A/R (MiB) & Host (GiB) \\",
        r"\hline",
    ]
    for model, method in zip("ABCDE", methods):
        results.append(" & ".join([method, *(msd(model, m, 5)
                       for m in ("auc_pr", "f1", "iou", "precision", "recall"))]) + r" \\")
        gpu = f'{mean(model, "peak_gpu_allocated_mib"):.1f}/{mean(model, "peak_gpu_reserved_mib"):.1f}'
        efficiency.append(" & ".join([
            method, f'{mean(model, "parameters") / 1e6:.3f}',
            f'{mean(model, "trainable") / 1e6:.3f}', msd(model, "wall_seconds", 1),
            f'{mean(model, "mean_epoch_seconds"):.2f}', f'{mean(model, "updates"):.0f}',
            f'{mean(model, "training_tiles_s"):.1f}', f'{mean(model, "end_to_end_tiles_s"):.1f}',
            gpu, f'{mean(model, "peak_host_working_set_mib") / 1024:.2f}',
        ]) + r" \\")
    ending = [r"\hline", r"\end{tabular}"]
    for path, lines in (("ferid_multiseed_results.tex", results), ("ferid_efficiency.tex", efficiency)):
        close = ["}"] if path == "ferid_efficiency.tex" else []
        (tables / path).write_bytes("\n".join(lines + ending + close + [r"\end{table*}", ""]).encode())
    print("Audited 15 records, 100 summaries and nine paired rows; wrote two IEEE tables.")


if __name__ == "__main__":
    main()
