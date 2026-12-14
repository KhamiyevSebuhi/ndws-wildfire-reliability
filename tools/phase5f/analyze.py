"""Independently replay the Phase 5F checkpoints and write validation comparisons."""
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import SequentialSampler

from src.constants import N_CHANNELS, PREV_FIRE_IDX
from src.data import load_split
from src.metrics import compute_metrics
from src.models.segformer import MIT_B0_REVISION, MIT_B0_SHA256
from src.train import build_model, build_optimizer, make_loaders, masked_focal, validate
from tools.phase5d.analyze import ARTIFACTS, HIST_EDGES, alert_budgets, score_distribution
from tools.phase5d.preflight import DATASET, read_json, sha256
from tools.phase5f.preflight import CONFIGS, CONTROL, ROOT, config, write_json

OUTPUT = Path("results/phase5f")


def verify(run, expected, label, registry, preflight, *, output=OUTPUT,
           study="phase5f_pretrained_segformer", check_scratch_order=False, epochs=30):
    cfg = config(run / "config.yaml")
    provenance = read_json(run / "provenance.json")
    metrics = read_json(run / "metrics.json")
    trajectory = [json.loads(line) for line in (run / "epoch_telemetry.jsonl").read_text().splitlines()]
    assert [r for r in registry if r["run_id"] == run.name] == [provenance]
    assert cfg == expected and not cfg["amp"] and cfg["loss"] == "focal"
    assert provenance["status"] == "completed" and provenance["validation_scope"] == "full"
    assert provenance["dataset_fingerprint"] == DATASET and provenance["precision"] == "fp32"
    assert not provenance["resumed"] and not provenance["tracked_code_dirty"]
    assert len(trajectory) == len(metrics["history"]) == provenance["epochs_completed"] == epochs
    assert [r["epoch"] for r in trajectory] == list(range(1, epochs + 1))
    assert all(r["optimizer_steps"] == 468 and r["samples_seen"] == 14976 for r in trajectory)
    updates = epochs * 468
    assert provenance["optimizer_steps"] == updates
    for epoch, recorded in zip(trajectory, metrics["history"]):
        assert all(epoch[key] == value for key, value in recorded.items())
    best = max(trajectory, key=lambda row: row["val"]["auc_pr"])
    assert best["epoch"] == metrics["best_epoch"] == provenance["best_epoch"]
    assert best["val"] == metrics["val"] == provenance["validation"]
    hashes = {name: sha256(run / name) for name in ARTIFACTS}
    assert hashes["config.yaml"] == provenance["config_fingerprint"]
    learning_rates = {"encoder": cfg.get("encoder_learning_rate", cfg["learning_rate"]),
                      "decoder": cfg.get("decoder_learning_rate", cfg["learning_rate"])}
    observed_order = check_scratch_order or (label != "Scratch" and study is not None)
    if label == "Scratch" or study is None:
        assert provenance["kind"] == "official"
        assert hashes == read_json(run / "verification.json")["sha256"]
    else:
        assert provenance["kind"] == "improvement_study" and provenance["study"] == study
    if cfg["model"] == "segformer_b0_pretrained":
        assert provenance["source_revision"] == MIT_B0_REVISION and provenance["source_sha256"] == MIT_B0_SHA256
    if cfg["model"] == "segformer_b0_pretrained" or "encoder_learning_rate" in cfg:
        assert provenance["learning_rates"] == learning_rates
        assert all(r["learning_rates"] == learning_rates for r in trajectory)
    if observed_order:
        assert [r["train_order_sha256"] for r in trajectory] == preflight["expected_train_order"]
        assert all(r["train_order_samples"] == 14976 for r in trajectory)

    device = torch.device("cuda")
    model = build_model(cfg, restore=True)
    policy = build_optimizer(model, cfg)
    last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    assert last["config"] == cfg and last["history"] == metrics["history"] and last["best_epoch"] == best["epoch"]
    assert "torch_rng" in last and "cuda_rng" in last
    saved_groups = last["optimizer"]["param_groups"]
    assert len(saved_groups) == len(policy.param_groups)
    for saved, expected_group in zip(saved_groups, policy.param_groups):
        for field in ("lr", "weight_decay", "name"):
            assert saved.get(field) == expected_group.get(field)
        for identifier, parameter in zip(saved["params"], expected_group["params"], strict=True):
            slot = last["optimizer"]["state"][identifier]
            assert int(slot["step"].item()) == updates and slot["exp_avg"].shape == parameter.shape
    assert len(last["optimizer"]["state"]) == sum(len(group["params"]) for group in saved_groups)
    policy.load_state_dict(last["optimizer"])
    assert [g["lr"] for g in policy.param_groups] == [g["lr"] for g in saved_groups]
    del last, policy
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True), strict=True)
    model.to(device)
    raw, labels = load_split("val", cfg["data_dir"])
    loader = make_loaders(cfg, list(range(N_CHANNELS)), device, best["epoch"])["val"]
    assert isinstance(loader.sampler, SequentialSampler) and not loader.drop_last and len(loader.dataset) == len(labels)
    for index in (0, 938, 1876):
        _, y, valid = loader.dataset[index]
        np.testing.assert_array_equal(y[0].numpy(), labels[index] == 1)
        np.testing.assert_array_equal(valid[0].numpy(), labels[index] != -1)
    probs, official = validate(model, loader, labels, device, False, masked_focal, check_logits=True)
    assert set(official) == set(metrics["val"])
    for key, value in official.items():
        assert math.isclose(value, metrics["val"][key], abs_tol=1e-7), (label, key, value)
    export = np.load(run / "val_pred.npy", mmap_mode="r")
    assert probs.shape == export.shape == (1877, 64, 64) and export.dtype == np.float16
    assert np.isfinite(export).all() and 0 <= export.min() <= export.max() <= 1
    np.testing.assert_array_equal(export, probs.astype(np.float16))
    export_metrics = compute_metrics(export, labels)
    new_metrics = compute_metrics(probs, labels, valid=raw[:, PREV_FIRE_IDX] == 0)
    tiles = sum(r["samples_seen"] for r in trajectory)
    receipt_path = output / f"{run.name}_verification.json"
    receipt = dict(
        verified=True, run_id=run.name, data_fingerprint=DATASET, sha256=hashes,
        source_revision=provenance.get("source_revision"), source_sha256=provenance.get("source_sha256"),
        code_commit=provenance["code_commit"], prediction_shape=list(export.shape), prediction_dtype=str(export.dtype),
        exact_match_to_reexported_best_checkpoint=True, validation_order="original sequential order",
        best_epoch=best["epoch"], optimizer_slots_verified=True, learning_rates=learning_rates,
        train_order=(f"{epochs} observed hashes match preflight" if observed_order
                     else "reconstructed for scratch" if label == "Scratch" else "reconstructed for comparator"),
        official_float32_metrics=official, serialized_float16_metrics=export_metrics,
    )
    write_json(receipt_path, receipt)
    return dict(
        arm=label, run_id=run.name, config_sha256=hashes["config.yaml"],
        receipt=receipt_path.as_posix(), learning_rates=learning_rates, epochs=epochs, optimizer_updates=updates,
        best_epoch=best["epoch"], overall=official, new_fire=new_metrics,
        alert_budgets=alert_budgets(probs, labels), score_distributions=score_distribution(probs, labels),
        float16_delta_ap=export_metrics["auc_pr"] - official["auc_pr"], trajectory=trajectory,
        parameters=sum(p.numel() for p in model.parameters()), wall_seconds=provenance["runtime_seconds"],
        mean_epoch_seconds=sum(r["epoch_seconds"] for r in trajectory) / epochs,
        training_tiles_per_second=tiles / sum(r["train_seconds"] for r in trajectory),
        end_to_end_tiles_per_second=tiles / provenance["runtime_seconds"],
        peak_gpu_allocated_mib=provenance["peak_allocated_gpu_mib"],
        peak_gpu_reserved_mib=provenance["peak_reserved_gpu_mib"],
        peak_host_working_set_mib=provenance["host_peak_working_set_mib"],
    )


def difference(new, old):
    return dict(overall_ap=new["overall"]["auc_pr"] - old["overall"]["auc_pr"],
                new_fire_ap=new["new_fire"]["auc_pr"] - old["new_fire"]["auc_pr"],
                recall_at_1pct=new["alert_budgets"]["0.01"]["recall"] - old["alert_budgets"]["0.01"]["recall"])


def report(rows, preflight, smoke):
    scratch, a1, a2 = rows
    differences = {"A1_minus_scratch": difference(a1, scratch), "A2_minus_A1": difference(a2, a1),
                   "A2_minus_scratch": difference(a2, scratch)}
    gates = {}
    for arm in ("A1", "A2"):
        diff = differences[f"{arm}_minus_scratch"]
        gates[arm] = dict(overall_ap=diff["overall_ap"] >= .020, new_fire=diff["new_fire_ap"] >= -.010,
                          recall_at_1pct=diff["recall_at_1pct"] >= .050)
    write_json(OUTPUT / "summary.json", dict(
        initialization=preflight, smoke=smoke, runs=rows, paired_differences=differences,
        practical_screen=gates, histogram_edges=HIST_EDGES.tolist(),
        contextual_unet_ap=read_json(Path("runs/phase4_unet_focal_fp32_seed42/metrics.json"))["val"]["auc_pr"],
    ))
    lines = []
    for r in rows:
        line = {k: v for k, v in r.items() if isinstance(v, (str, int, float))}
        line.update({f"lr_{k}": v for k, v in r["learning_rates"].items()})
        for name in ("overall", "new_fire"):
            line.update({f"{name}_{k}": v for k, v in r[name].items()})
        for budget, metrics in r["alert_budgets"].items():
            line.update({f"budget_{budget}_{k}": v for k, v in metrics.items() if isinstance(v, (int, float))})
            line.update({f"budget_{budget}_tile_fp_{k}": v
                         for k, v in metrics["false_alert_pixels_per_tile"].items()})
        lines.append(line)
    with (OUTPUT / "per_run.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for line in lines for k in line)))
        writer.writeheader()
        writer.writerows(lines)
    print(json.dumps(dict(paired_differences=differences, practical_screen=gates), indent=2), flush=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preflight = read_json(ROOT / "preflight.json")
    smoke = read_json(ROOT / "smoke/report.json")
    registry = [json.loads(line) for line in Path("runs/experiment_registry.jsonl").read_text().splitlines()]
    rows = []
    for path, label in zip([CONTROL / "config.yaml", *CONFIGS], ["Scratch", "A1", "A2"]):
        cfg = config(path)
        if label != "Scratch":
            assert sha256(path) == preflight["arms"][int(label[-1]) - 1]["config_sha256"]
        rows.append(verify(Path(cfg["run_dir"]), cfg, label, registry, preflight))
        print(f"Verified {label}", flush=True)
    report(rows, preflight, smoke)


if __name__ == "__main__":
    main()
