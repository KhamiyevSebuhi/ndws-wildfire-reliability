"""Replay Phase 5D best checkpoints on validation and write separate study results."""
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import SequentialSampler

from src.constants import INPUT_CHANNELS, PREV_FIRE_IDX
from src.data import load_split
from src.metrics import compute_metrics, scores_from_counts
from src.train import build_model, make_loaders, resolve_loss, validate
from tools.phase4.preflight import digest as phase4_initialization_digest
from tools.phase5d.preflight import CONFIGS, CONTROL, DATASET, read_json, sha256

OUTPUT = Path("results/phase5d")
BUDGETS = (0.005, 0.01, 0.02)
ARTIFACTS = ("config.yaml", "metrics.json", "provenance.json", "best.pt", "last.pt",
             "epoch_telemetry.jsonl", "val_pred.npy")
HIST_EDGES = np.geomspace(1e-8, 1, 65)


def alert_budgets(scores, labels):
    valid = labels != -1
    scores_valid = scores[valid]
    positive = labels[valid] == 1
    tiles = (np.flatnonzero(valid) // math.prod(labels.shape[1:])).astype(np.int32)
    # Only the largest 2% are needed. Keep score groups intact at the cutoff.
    limit = int(max(BUDGETS) * scores_valid.size)
    top = np.partition(scores_valid, scores_valid.size - limit)[-limit:]
    top.sort()
    results = {}
    for fraction in BUDGETS:
        alerts = int(fraction * scores_valid.size)
        boundary = float(top[-alerts])
        above = scores_valid > boundary
        tied = scores_valid == boundary
        weight = (alerts - above.sum()) / tied.sum()
        tp = float(np.count_nonzero(above & positive) + weight * np.count_nonzero(tied & positive))
        fp = alerts - tp
        fn = int(positive.sum()) - tp
        false_tiles = np.bincount(tiles[above & ~positive], minlength=len(labels)).astype(float)
        false_tiles += weight * np.bincount(tiles[tied & ~positive], minlength=len(labels))
        results[str(fraction)] = {
            **scores_from_counts(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn, "alerts": alerts,
            "boundary_score": boundary, "boundary_ties": int(tied.sum()), "tie_fraction": float(weight),
            "false_alert_pixels_per_tile": {
                "mean": float(false_tiles.mean()), "median": float(np.median(false_tiles)),
                "p95": float(np.quantile(false_tiles, .95)), "max": float(false_tiles.max()),
            },
        }
    return results


def score_distribution(scores, labels):
    summary = {}
    for name, target in (("negative", 0), ("positive", 1)):
        values = scores[labels == target]
        quantiles = (.01, .10, .50, .90, .99)
        bins = np.histogram(np.maximum(values, HIST_EDGES[0]), bins=HIST_EDGES)[0]
        summary[name] = dict(count=int(values.size), share_at_least_half=float((values >= .5).mean()),
                             quantiles=dict(zip(map(str, quantiles), np.quantile(values, quantiles).tolist())),
                             histogram_counts=bins.tolist())
    return summary


def verify(run, expected_cfg, arm, preflight, registry):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    metrics = read_json(run / "metrics.json")
    provenance = read_json(run / "provenance.json")
    telemetry = [json.loads(line) for line in (run / "epoch_telemetry.jsonl").read_text().splitlines()]
    assert [row for row in registry if row["run_id"] == run.name] == [provenance]
    assert provenance["status"] == "completed" and not provenance["resumed"]
    assert not provenance["tracked_code_dirty"] and provenance["dataset_fingerprint"] == DATASET
    assert cfg == expected_cfg and cfg["amp"] is False and cfg["model"] == "unet"
    assert provenance["precision"] == "fp32" and provenance["validation_scope"] == "full"
    assert [row["epoch"] for row in telemetry] == list(range(1, len(telemetry) + 1))
    assert len(telemetry) == len(metrics["history"]) == provenance["epochs_completed"]
    assert sum(row["optimizer_steps"] for row in telemetry) == provenance["optimizer_steps"]
    for row, record in zip(telemetry, metrics["history"]):
        assert all(row[key] == value for key, value in record.items())
    screened = telemetry[:15]
    assert len(screened) == 15 and all(row["optimizer_steps"] == 468 for row in screened)
    hashes = {name: sha256(run / name) for name in ARTIFACTS}
    assert hashes["config.yaml"] == provenance["config_fingerprint"]
    if arm == "Focal control":
        assert provenance["kind"] == "official"
        assert hashes == read_json(run / "verification.json")["sha256"]
    else:
        assert provenance["kind"] == "improvement_study"
        assert provenance["study"] == "phase5d_loss_screen" and len(telemetry) == 15
        assert [row["train_order_sha256"] for row in telemetry] == preflight["expected_train_order"]
        assert all(row["train_order_samples"] == 14976 for row in telemetry)
    best = max(screened, key=lambda row: row["val"]["auc_pr"])
    assert best["epoch"] == metrics["best_epoch"] == provenance["best_epoch"]
    last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    assert last["history"] == metrics["history"] and last["best_epoch"] == best["epoch"]
    assert last["config"] == cfg and "torch_rng" in last and "cuda_rng" in last
    for group in last["optimizer"]["param_groups"]:
        assert group["lr"] == .001 and group["weight_decay"] == .0001
    assert all(int(value["step"].item()) == provenance["optimizer_steps"]
               for value in last["optimizer"]["state"].values())
    del last

    device = torch.device("cuda")
    model = build_model(cfg, restore=True).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    raw, labels = load_split("val", cfg["data_dir"])
    loader = make_loaders(cfg, list(range(len(INPUT_CHANNELS))), device, best["epoch"])["val"]
    assert isinstance(loader.sampler, SequentialSampler) and not loader.drop_last
    for index in (0, 938, 1876):
        _, target, valid = loader.dataset[index]
        np.testing.assert_array_equal(target.numpy()[0], labels[index] == 1)
        np.testing.assert_array_equal(valid.numpy()[0], labels[index] != -1)
    loss, weight = resolve_loss(cfg, device)
    assert weight == metrics["pos_weight"]
    full, evaluated = validate(model, loader, labels, device, False, loss, check_logits=True)
    assert metrics["val"] == provenance["validation"]
    for key, value in evaluated.items():
        assert math.isclose(value, metrics["val"][key], abs_tol=1e-7), (arm, key, value, metrics["val"][key])
    archived = np.load(run / "val_pred.npy", mmap_mode="r")
    assert full.dtype == np.float32 and archived.shape == full.shape == (1877, 64, 64)
    assert archived.dtype == np.float16 and 0 <= archived.min() <= archived.max() <= 1
    np.testing.assert_array_equal(archived, full.astype(np.float16))
    new_fire = raw[:, PREV_FIRE_IDX] == 0
    new_metrics = compute_metrics(full, labels, valid=new_fire)
    quantized = compute_metrics(archived, labels)
    receipt = {
        "run_id": run.name, "verified": True, "best_epoch": best["epoch"],
        "dataset_fingerprint": DATASET, "code_commit": provenance["code_commit"],
        "sha256": hashes, "validation_order": "original sequential validation order",
        "checkpoint_float16_export_exact": True, "prediction_shape": list(archived.shape),
        "prediction_dtype": str(archived.dtype), "float32_evaluation": evaluated,
        "float16_export_evaluation": quantized,
        "train_order": "reconstructed for control" if arm == "Focal control" else "15 observed hashes match preflight",
    }
    result = {
        "arm": arm, "run_id": run.name, "loss": cfg["loss"], "positive_weight": weight,
        "overall": evaluated, "new_fire": new_metrics, "alert_budgets": alert_budgets(full, labels),
        "score_distributions": score_distribution(full, labels),
        "float16_minus_float32_ap": quantized["auc_pr"] - evaluated["auc_pr"],
        "best_epoch": best["epoch"], "screen_epochs": len(screened), "screen_optimizer_updates": 7020,
        "recorded_run_epochs": len(telemetry), "recorded_run_optimizer_updates": provenance["optimizer_steps"],
        "whole_run_seconds": provenance["runtime_seconds"],
        "first_15_epoch_seconds": sum(row["epoch_seconds"] for row in screened),
        "training_loop_tiles_s": sum(row["samples_seen"] for row in screened) /
                                sum(row["train_seconds"] for row in screened),
        "peak_allocated_gpu_mib_through_epoch15": max(row["cumulative_peak_allocated_mib"] for row in screened),
        "peak_reserved_gpu_mib_through_epoch15": max(row["cumulative_peak_reserved_mib"] for row in screened),
        "peak_host_working_set_mib_through_epoch15": max(row["host_peak_working_set_mib"] for row in screened),
        "parameters": sum(p.numel() for p in model.parameters()), "config_sha256": hashes["config.yaml"],
        "trajectory": screened, "verification_receipt": (OUTPUT / f"{run.name}_verification.json").as_posix(),
    }
    Path(result["verification_receipt"]).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return result


def screen(rows):
    control = rows[0]
    for row in rows:
        ap = row["overall"]["auc_pr"] - control["overall"]["auc_pr"]
        new_ap = row["new_fire"]["auc_pr"] - control["new_fire"]["auc_pr"]
        recall = row["alert_budgets"]["0.01"]["recall"] - control["alert_budgets"]["0.01"]["recall"]
        row["deltas_from_control"] = dict(overall_ap=ap, new_fire_ap=new_ap, recall_at_1pct=recall)
        row["gate_results"] = dict(overall_ap=ap >= .020, new_fire_guardrail=new_ap >= -.010,
                                   recall_at_1pct=recall >= .050)
        row["passes_all_gates"] = all(row["gate_results"].values())
    return sorted(rows[1:], key=lambda row: (row["overall"]["auc_pr"], row["new_fire"]["auc_pr"],
                                             row["alert_budgets"]["0.01"]["recall"]), reverse=True)


def reports(rows, preflight):
    ranking = screen(rows)
    summary = dict(dataset_fingerprint=DATASET, preflight=preflight, runs=rows,
                   ranking_by_ap=[row["arm"] for row in ranking],
                   qualified=[row["arm"] for row in ranking if row["passes_all_gates"]],
                   score_histogram_edges=HIST_EDGES.tolist(),
                   primary_target=.020, secondary_recall_target=.050, new_fire_ap_margin=-.010)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    flat = []
    for row in rows:
        line = {key: value for key, value in row.items() if isinstance(value, (str, float, int, type(None)))}
        for prefix in ("overall", "new_fire"):
            line.update({f"{prefix}_{key}": value for key, value in row[prefix].items()})
        for fraction, values in row["alert_budgets"].items():
            line.update({f"budget_{fraction}_{key}": values[key]
                         for key in ("precision", "recall", "f1", "tp", "fp", "fn")})
        flat.append(line)
    with (OUTPUT / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(json.dumps({key: value for key, value in summary.items() if key not in
                      ("runs", "preflight", "score_histogram_edges")}, indent=2))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preflight = read_json(Path("runs/phase5d_preflight.json"))
    registry = [json.loads(line) for line in Path("runs/experiment_registry.jsonl").read_text().splitlines()]
    inventory = read_json(Path("results/phase5a_handoff_receipt.json"))["manifest"]
    assert inventory["dataset_fingerprint"] == DATASET
    validation_hashes = inventory["validation_reconstruction_hashes"]
    for filename, record in validation_hashes.items():
        path = Path(filename)
        assert path.stat().st_size == record["bytes"] and sha256(path) == record["sha256"]
    preflight["validation_and_stats_hashes"] = validation_hashes
    base = yaml.safe_load((CONTROL / "config.yaml").read_text())
    torch.manual_seed(base["seed"])
    phase4_initial_hash = phase4_initialization_digest(build_model(base).state_dict())
    policy = read_json(Path("results/phase4_seed42_initialization.json"))
    assert phase4_initial_hash == policy["initialization"]["unet"]["state_sha256"]
    preflight["archived_initialization_sha256"] = phase4_initial_hash
    preflight["cudnn_allow_tf32"] = policy["cudnn_allow_tf32"]
    preflight["matmul_precision"] = policy["matmul_precision"]
    rows = [verify(CONTROL, base, "Focal control", preflight, registry)]
    for path in CONFIGS:
        cfg = yaml.safe_load(path.read_text())
        run = Path(cfg["run_dir"])
        if not any(row["run_id"] == run.name for row in registry):
            print(f"{path.stem.upper()} has no completed registry entry", flush=True)
            continue
        rows.append(verify(run, cfg, path.stem.upper(), preflight, registry))
        print(f"Verified {run.name}", flush=True)
    reports(rows, preflight)


if __name__ == "__main__":
    main()
