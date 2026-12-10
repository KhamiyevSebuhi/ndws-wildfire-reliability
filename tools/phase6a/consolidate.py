"""Audit the NDWS validation inventory and replay only missing FP32 diagnostics."""
import csv
import json
import math
import subprocess
import time
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch.utils.data import SequentialSampler

from src.constants import N_CHANNELS, PREV_FIRE_IDX
from src.data import load_split
from src.metrics import compute_metrics
from src.models.resnet_transfer import IMAGENET_SHA256
from src.models.segformer import MIT_B0_REVISION, MIT_B0_SHA256
from src.train import build_model, build_optimizer, make_loaders, resolve_loss, validate
from tools.phase5d.analyze import ARTIFACTS, alert_budgets
from tools.phase5d.preflight import DATASET, read_json, sha256
from tools.phase5f.preflight import config, write_json
from tools.phase5g.preflight import registry
from tools.phase5i.preflight import verify_archive

OUT = Path("results/phase6a")
DATA = Path("data/processed")
MODELS = {
    "unet": "Standard U-Net",
    "segformer_b0_scratch": "SegFormer-B0 scratch",
    "resnet18_unet_scratch": "ResNet18 U-Net scratch",
    "resnet18_unet_pretrained": "ResNet18 U-Net ImageNet full",
    "resnet18_unet_frozen": "ResNet18 U-Net ImageNet frozen",
    "segformer_b0_pretrained": "SegFormer-B0 ImageNet shared LR",
}
ARCHIVE_PHASES = ("phase5d", "phase5f", "phase5g", "phase5h", "phase5j")
SEEDS = (42, 43, 44)


def previous_diagnostics():
    indexed = {}
    for phase in ARCHIVE_PHASES:
        for row in read_json(Path("results", phase, "summary.json"))["runs"]:
            run_id = row["run_id"]
            receipt = Path(row.get("receipt", row.get("verification_receipt")))
            verified = read_json(receipt)
            assert verified["verified"] and verified["run_id"] == run_id
            indexed[run_id] = (row, receipt, verified["sha256"])
    return indexed


def source_and_adaptation(cfg):
    model = cfg["model"]
    adapted = model in ("resnet18_unet_pretrained", "resnet18_unet_frozen", "resnet18_hybrid_unet",
                        "segformer_b0_pretrained")
    if model == "segformer_b0_pretrained":
        source = dict(id="nvidia/mit-b0", revision=MIT_B0_REVISION, sha256=MIT_B0_SHA256,
                      terms="NVIDIA SegFormer noncommercial research/evaluation")
    elif adapted:
        source = dict(id="torchvision ResNet18 IMAGENET1K_V1", sha256=IMAGENET_SHA256)
    else:
        source = None
    return source, ("RGB mean replicated over 12 physical channels and scaled by 3/12" if adapted
                    else "native 12-channel layer initialized from scratch")


def group(entry, cfg):
    if entry["kind"] == "official":
        return "A", MODELS[cfg["model"]]
    study = entry["study"]
    if study == "phase5d_loss_screen":
        return "C", f"U-Net {cfg['loss']}"
    if study == "phase5h_hybrid":
        return "E", "Independent hybrid"
    if "encoder_learning_rate" in cfg:
        return "D", ("ResNet18 U-Net ImageNet differential LR" if cfg["model"].startswith("resnet")
                     else "SegFormer-B0 ImageNet differential LR")
    assert study in ("phase5f_pretrained_segformer", "phase5g_segformer_replication")
    return "B", MODELS[cfg["model"]]


def close_metrics(actual, expected):
    assert set(actual) == set(expected)
    for name, value in actual.items():
        assert math.isclose(value, expected[name], abs_tol=1e-7), (name, value, expected[name])


def replay(run, cfg, model, best, archive, official, raw, labels):
    device = torch.device("cuda")
    start = time.perf_counter()
    model.load_state_dict(best, strict=True)
    model.to(device)
    loader = make_loaders(cfg, list(range(N_CHANNELS)), device, 1)["val"]
    assert isinstance(loader.sampler, SequentialSampler) and not loader.drop_last
    assert len(loader.dataset) == len(labels)
    for index in (0, 938, 1876):
        _, y, v = loader.dataset[index]
        np.testing.assert_array_equal(y[0].numpy(), labels[index] == 1)
        np.testing.assert_array_equal(v[0].numpy(), labels[index] != -1)
    loss, _ = resolve_loss(cfg, device)
    probabilities, metrics = validate(model, loader, labels, device, False, loss, check_logits=True)
    close_metrics(metrics, official)
    assert probabilities.dtype == np.float32
    np.testing.assert_array_equal(archive, probabilities.astype(np.float16))
    new_fire = compute_metrics(probabilities, labels, valid=raw[:, PREV_FIRE_IDX] == 0)
    budgets = alert_budgets(probabilities, labels)
    quantization = compute_metrics(archive, labels)["auc_pr"] - metrics["auc_pr"]
    elapsed = time.perf_counter() - start
    print(f"Validation replay verified {run.name}: {elapsed:.2f} s", flush=True)
    return new_fire, budgets, quantization, elapsed


def audit(entry, hashes, previous, raw, labels):
    run = Path(entry["artifacts"]["best.pt"]).parent
    cfg = config(run / "config.yaml")
    cat, name = group(entry, cfg)
    assert run.name == entry["run_id"] and Path(cfg["run_dir"]) == run
    assert (cfg["model"], cfg["seed"], cfg["loss"]) == (entry["architecture"], entry["seed"], entry["loss"])
    assert cfg["amp"] is False and cfg["crop_size"] is None and cfg["channels"] is None
    assert entry["dataset_fingerprint"] == DATASET and entry["precision"] == "fp32"
    assert hashes["config.yaml"] == entry["config_fingerprint"] and not entry["tracked_code_dirty"]
    metrics = read_json(run / "metrics.json")
    telemetry = [json.loads(line) for line in (run / "epoch_telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(telemetry) == entry["epochs_completed"] == len(metrics["history"])
    assert all(all(t[k] == v for k, v in row.items()) for t, row in zip(telemetry, metrics["history"], strict=True))
    best_row = max(telemetry, key=lambda row: row["val"]["auc_pr"])
    assert best_row["epoch"] == entry["best_epoch"] == metrics["best_epoch"]
    assert metrics["val"] == entry["validation"] == best_row["val"]
    assert sum(t["optimizer_steps"] for t in telemetry) == entry["optimizer_steps"]
    assert all(t["optimizer_steps"] == 468 and t["samples_seen"] == 14976 for t in telemetry)

    model = build_model(cfg, restore=True)
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    blank = model.state_dict()
    for state in (best, last["model"]):
        assert state.keys() == blank.keys()
        assert all(value.shape == blank[key].shape and value.dtype == blank[key].dtype
                   for key, value in state.items())
    assert last["config"] == cfg and last["best_epoch"] == entry["best_epoch"]
    assert last["history"] == metrics["history"] and "torch_rng" in last and "cuda_rng" in last
    expected = build_optimizer(model, cfg).param_groups
    saved = last["optimizer"]["param_groups"]
    for left, right in zip(saved, expected, strict=True):
        assert (left.get("name"), left["lr"], left["weight_decay"]) == (
            right.get("name"), right["lr"], right["weight_decay"])
        for index, param in zip(left["params"], right["params"], strict=True):
            slot = last["optimizer"]["state"][index]
            assert slot["exp_avg"].shape == param.shape and int(slot["step"].item()) == entry["optimizer_steps"]
    archived = np.load(run / "val_pred.npy", mmap_mode="r", allow_pickle=False)
    assert archived.shape == (1877, 64, 64) and archived.dtype == np.float16
    assert np.isfinite(archived).all() and 0 <= archived.min() <= archived.max() <= 1
    parameter_count = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    del last
    if entry["run_id"] in previous:
        row, receipt, previous_hashes = previous[entry["run_id"]]
        assert previous_hashes == hashes
        close_metrics(row["overall"], metrics["val"])
        new_fire, budgets = row["new_fire"], row["alert_budgets"]
        quantization = (row["float16_delta_ap"] if "float16_delta_ap" in row else
                        row["float16_minus_float32_ap"])
        diagnostics = dict(kind="verified_prior_float32_replay", receipt=receipt.as_posix())
    else:
        new_fire, budgets, quantization, elapsed = replay(run, cfg, model, best, archived, metrics["val"], raw, labels)
        diagnostics = dict(kind="phase6a_validation_only_float32_replay", seconds=elapsed,
                           batches=len(labels) // 32 + 1, exact_float16_export=True)
    rates = dict(encoder=cfg.get("encoder_learning_rate", cfg["learning_rate"]),
                 decoder=cfg.get("decoder_learning_rate", cfg["learning_rate"]))
    if len(saved) == 2:
        assert all(t["learning_rates"] == rates for t in telemetry)
    tiles = sum(t["samples_seen"] for t in telemetry)
    source, adaptation = source_and_adaptation(cfg)
    return dict(
        category=cat, configuration=name, run_id=run.name, run_dir=run.as_posix(), seed=cfg["seed"],
        architecture=cfg["model"], initialization=entry["initialization"], frozen=entry["frozen"],
        source_weights=source, input_adaptation=adaptation, loss=cfg["loss"], loss_pos_weight=metrics["pos_weight"],
        learning_rates=rates, config=cfg, status=entry["status"], dataset_fingerprint=DATASET,
        code_commit=entry["code_commit"], hashes=hashes, parameter_count=parameter_count, trainable=trainable,
        optimizer_updates=entry["optimizer_steps"], epochs=entry["epochs_completed"], best_epoch=entry["best_epoch"],
        wall_seconds=entry["runtime_seconds"], mean_epoch_seconds=mean(t["epoch_seconds"] for t in telemetry),
        training_tiles_per_second=tiles / sum(t["train_seconds"] for t in telemetry),
        end_to_end_tiles_per_second=tiles / entry["runtime_seconds"],
        peak_gpu_allocated_mib=entry["peak_allocated_gpu_mib"], peak_gpu_reserved_mib=entry["peak_reserved_gpu_mib"],
        peak_host_working_set_mib=entry["host_peak_working_set_mib"],
        overall=metrics["val"], new_fire=new_fire, alert_budgets=budgets, float16_delta_ap=quantization,
        diagnostics=diagnostics, prediction_shape=list(archived.shape), prediction_dtype=str(archived.dtype),
        trajectory_ap=[t["val"]["auc_pr"] for t in telemetry], mean_val_seconds=mean(t["validation_seconds"] for t in telemetry),
    )


def flat(row):
    keys = ("category", "configuration", "run_id", "architecture", "initialization", "seed", "loss",
            "loss_pos_weight", "code_commit", "parameter_count", "trainable", "epochs", "best_epoch",
            "optimizer_updates", "wall_seconds", "mean_epoch_seconds", "training_tiles_per_second",
            "end_to_end_tiles_per_second", "peak_gpu_allocated_mib", "peak_gpu_reserved_mib",
            "peak_host_working_set_mib", "float16_delta_ap")
    info = {k: row[k] for k in keys}
    info.update(overall_ap=row["overall"]["auc_pr"], new_fire_ap=row["new_fire"]["auc_pr"])
    info.update({f"fixed_{k}": row["overall"][k] for k in ("precision", "recall", "f1", "iou", "tp", "fp", "fn")})
    for fraction, scores in row["alert_budgets"].items():
        for key in ("precision", "recall", "f1", "tp", "fp", "fn"):
            info[f"budget_{fraction}_{key}"] = scores[key]
        info[f"budget_{fraction}_mean_tile_fp"] = scores["false_alert_pixels_per_tile"]["mean"]
    info.update(encoder_lr=row["learning_rates"]["encoder"], decoder_lr=row["learning_rates"]["decoder"],
                dataset_fingerprint=DATASET, config_sha256=row["hashes"]["config.yaml"],
                checkpoint_sha256=row["hashes"]["best.pt"],
                validation_metric_precision="float32", diagnostics=row["diagnostics"]["kind"])
    return info


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def comparison_tables(rows):
    long, structured = [], {}
    for name in MODELS.values():
        sample = [flat(row) for row in rows if row["category"] in ("A", "B") and row["configuration"] == name]
        assert sorted(row["seed"] for row in sample) == list(SEEDS)
        structured[name] = {}
        for key, value in sample[0].items():
            if not isinstance(value, (int, float)) or key == "seed":
                continue
            values = [row[key] for row in sample]
            metric = dict(mean=mean(values), sample_sd=stdev(values))
            long.append(dict(configuration=name, metric=key, n=3, **metric))
            structured[name][key] = metric
    write_csv("multiseed_summary.csv", long)
    write_json(OUT / "multiseed_summary.json", structured)
    write_csv("single_seed_summary.csv", [flat(row) for row in rows if row["category"] not in ("A", "B")])

    index = {(row["configuration"], row["seed"]): flat(row) for row in rows}
    contrasts = [
        ("Standard U-Net minus scratch SegFormer", MODELS["unet"], MODELS["segformer_b0_scratch"], SEEDS,
         "Complete architectures; realized budgets differ."),
        ("Pretrained minus scratch ResNet", MODELS["resnet18_unet_pretrained"], MODELS["resnet18_unet_scratch"], SEEDS,
         "ImageNet plus stem adaptation; realized budgets differ."),
        ("Frozen minus full ResNet", MODELS["resnet18_unet_frozen"], MODELS["resnet18_unet_pretrained"], SEEDS,
         "Same initialization; freeze policy and realized budgets differ."),
        ("Pretrained minus scratch SegFormer", MODELS["segformer_b0_pretrained"], MODELS["segformer_b0_scratch"], SEEDS,
         "ImageNet plus stem adaptation; same realized budget."),
        ("SegFormer differential minus shared LR", "SegFormer-B0 ImageNet differential LR",
         MODELS["segformer_b0_pretrained"], (42,), "Same starting state and fixed budget."),
        ("ResNet differential minus shared LR", "ResNet18 U-Net ImageNet differential LR",
         MODELS["resnet18_unet_pretrained"], (42,), "Same starting state and realized budget."),
        ("Hybrid minus full ResNet", "Independent hybrid", MODELS["resnet18_unet_pretrained"], (42,),
         "Shared initialization and realized budget; the full added module and capacity change."),
    ]
    for name in sorted({r["configuration"] for r in rows if r["category"] == "C"}):
        contrasts.append((name + " minus archived Focal", name, MODELS["unet"], (42,),
                          "Archived Focal best epoch 13 lies within the 15-epoch screen. Compute deltas "
                          "compare full runs; the archived control completed 19 epochs."))
    pairs = []
    for label, first, second, seeds, caveat in contrasts:
        for seed in seeds:
            a, b = index[first, seed], index[second, seed]
            pairs.append(dict(comparison=label, seed=seed, candidate=a["run_id"], control=b["run_id"], caveat=caveat,
                              **{f"delta_{k}": a[k] - b[k] for k in (
                                  "overall_ap", "new_fire_ap", "budget_0.01_recall", "fixed_f1", "wall_seconds",
                                  "optimizer_updates", "peak_gpu_allocated_mib")}))
    write_csv("matched_comparisons.csv", pairs)
    write_json(OUT / "matched_summary.json", {
        label: {key: dict(mean=mean(row[key] for row in subset),
                          sample_sd=stdev(row[key] for row in subset) if len(subset) > 1 else None)
                for key in subset[0] if key.startswith("delta_")}
        for label, *_ in contrasts for subset in ([row for row in pairs if row["comparison"] == label],)
    })


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entries = [r for r in registry() if r["status"] == "completed" and r["kind"] in ("official", "improvement_study")]
    hashes = verify_archive()
    newer = [r for r in entries if r.get("study") == "phase5j_resnet18_differential"]
    assert len(newer) == 1
    run = Path(newer[0]["artifacts"]["best.pt"]).parent
    receipt = read_json(Path("results/phase5j") / f"{run.name}_verification.json")
    assert receipt["verified"] and receipt["run_id"] == run.name and set(receipt["sha256"]) == set(ARTIFACTS)
    for name, expected in receipt["sha256"].items():
        assert sha256(run / name) == expected
    hashes[run.name] = receipt["sha256"]
    assert len(entries) == len(hashes) == len({r["run_id"] for r in entries}) == 25
    for row in entries:
        assert row == read_json(Path(row["artifacts"]["provenance.json"]))
    for commit in {entry["code_commit"] for entry in entries}:
        subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], check=True)
    meta = read_json(DATA / "meta.json")
    assert meta["dataset_fingerprint_sha256"] == DATASET and meta["subset"] is None
    assert {k: v["n"] for k, v in meta["splits"].items()} == {"train": 14979, "val": 1877}
    assert not any(meta["overlap"].values())
    reconstruction = read_json(Path("results/phase5a_handoff_receipt.json"))["manifest"]["validation_reconstruction_hashes"]
    for path, item in reconstruction.items():
        assert sha256(Path(path)) == item["sha256"] and Path(path).stat().st_size == item["bytes"]
    print("Archive digests verified for all 25 completed runs.", flush=True)
    raw, labels = load_split("val", DATA)
    previous = previous_diagnostics()
    rows = [audit(entry, hashes[entry["run_id"]], previous, raw, labels) for entry in entries]
    assert Counter(row["category"] for row in rows) == {"A": 15, "B": 3, "C": 4, "D": 2, "E": 1}
    rows.sort(key=lambda row: (row["category"], row["configuration"], row["seed"]))
    replayed = [r["run_id"] for r in rows if r["diagnostics"]["kind"].startswith("phase6a")]
    write_json(OUT / "experiment_registry.json", dict(
        scope="validation", dataset_fingerprint=DATASET, completed_training_runs=len(rows),
        model_metric_precision="float32", validation_reconstruction_hashes=reconstruction,
        replayed_run_ids=replayed, blocked=[read_json(Path("results/phase5i/status.json"))],
        runs=rows))
    write_csv("per_run.csv", [flat(row) for row in rows])
    comparison_tables(rows)
    print(f"Consolidated {len(rows)} runs; filled {len(replayed)} missing FP32 diagnostics.", flush=True)


if __name__ == "__main__":
    main()
