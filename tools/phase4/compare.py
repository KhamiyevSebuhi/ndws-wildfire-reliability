"""Build validation-only seed-42 comparisons from the five verification receipts."""
import csv
import json
from pathlib import Path


MODELS = (
    ("A", "Standard U-Net", "unet"),
    ("B", "SegFormer-B0 scratch", "segformer"),
    ("C", "ResNet18 U-Net scratch", "resnet18_unet_scratch"),
    ("D", "ResNet18 U-Net ImageNet full", "resnet18_unet_pretrained"),
    ("E", "ResNet18 U-Net ImageNet frozen", "resnet18_unet_frozen"),
)
METRICS = ("auc_pr", "f1", "iou", "precision", "recall", "tp", "fp", "fn")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def model_result(letter, name, init, baseline):
    run = Path("runs", init["run"])
    p = read_json(run / "provenance.json")
    v = read_json(run / "verification.json")
    m = read_json(run / "metrics.json")
    assert v["verified"] and v["exact_match_to_reexported_best_checkpoint"]
    assert p["validation_scope"] == "full" and p["seed"] == 42
    assert p["precision"] == "fp32" and p["loss"] == "focal"
    assert v["float32_evaluation"] == m["val"] == p["validation"]
    assert v["prediction_shape"] == [1877, 64, 64] and v["prediction_dtype"] == "float16"
    assert v.get("parameters", init["parameters"]) == init["parameters"]
    assert v.get("trainable_parameters", init["trainable"]) == init["trainable"]
    row = {
        "experiment": letter, "model": name, "run_id": p["run_id"],
        "architecture": p["architecture"], "initialization": p["initialization"],
        "frozen": p["frozen"], "parameters": init["parameters"], "trainable": init["trainable"],
        "code_commit": p["code_commit"], "dataset_fingerprint": p["dataset_fingerprint"],
        "config_fingerprint": p["config_fingerprint"], "epochs": p["epochs_completed"],
        "best_epoch": p["best_epoch"], "updates": p["optimizer_steps"],
        "early_stopped": p["epochs_completed"] < 30, "threshold": m["selected_threshold"],
        **{metric: m["val"][metric] for metric in METRICS},
        "probability_min": v["prediction_min"], "probability_max": v["prediction_max"],
        "wall_seconds": p["runtime_seconds"], "mean_epoch_seconds": v["timing"]["mean_epoch_seconds"],
        "training_tiles_s": v["timing"]["training_loop_tiles_s"],
        "end_to_end_tiles_s": v["timing"]["end_to_end_tiles_s"],
        "peak_gpu_allocated_mib": p["peak_allocated_gpu_mib"],
        "peak_gpu_reserved_mib": p["peak_reserved_gpu_mib"],
        "peak_host_working_set_mib": p["host_peak_working_set_mib"],
        "ap_delta_vs_logreg_nbr": m["val"]["auc_pr"] - baseline["logreg_nbr"]["auc_pr"],
        "f1_delta_vs_logreg_nbr_different_threshold": m["val"]["f1"] - baseline["logreg_nbr"]["f1"],
        "f1_delta_vs_persistence": m["val"]["f1"] - baseline["persistence"]["f1"],
    }
    detail = {
        **row, "prediction_shape": v["prediction_shape"], "prediction_dtype": v["prediction_dtype"],
        "validation_order": "sequential official validation order",
        "fp32_metrics": v["float32_evaluation"], "float16_metrics": v["float16_export_evaluation"],
        "float16_minus_fp32": {metric: v["float16_export_evaluation"][metric] -
                                v["float32_evaluation"][metric] for metric in METRICS},
        "timing": v["timing"], "history": m["history"],
        "frozen_tensors_verified": v.get("frozen_parameters_and_buffers_verified"),
        "files": {file: (run / file).as_posix() for file in (*v["sha256"], "verification.json")},
        "sha256": v["sha256"],
    }
    return row, detail


def main():
    preflight = read_json("results/phase4_seed42_initialization.json")
    with Path("results/baselines_val.csv").open(newline="", encoding="utf-8") as stream:
        baseline = {row["model"]: {key: float(value) for key, value in row.items() if key != "model"}
                    for row in csv.DictReader(stream)}
    baseline = {key: baseline[key] for key in ("logreg_nbr", "persistence")}
    pairs = [model_result(letter, name, preflight["initialization"][key], baseline)
             for letter, name, key in MODELS]
    rows, details = zip(*pairs)
    assert {row["dataset_fingerprint"] for row in rows} == {preflight["dataset_fingerprint"]}
    assert {row["threshold"] for row in rows} == {.5}
    with Path("results/phase4_seed42_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = list(rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({**row, "frozen": ",".join(row["frozen"])} for row in rows)
    report = {
        "primary_metric": "validation average precision",
        "seed": 42, "scope": "official validation only", "baseline": baseline,
        "baseline_threshold_note": "logreg_nbr uses validation-selected 0.0317; persistence and neural runs use 0.5",
        "initialization_evidence": "results/phase4_seed42_initialization.json",
        "models": details,
    }
    Path("results/phase4_seed42_comparison.json").write_bytes(
        (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
