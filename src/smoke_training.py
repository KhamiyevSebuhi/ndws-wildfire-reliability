"""Bounded SegFormer diagnostics using the shared train and validation loops."""

import json
import statistics
import tempfile
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import yaml

from .constants import N_CHANNELS, PREV_FIRE_IDX, SIZE, WEATHER_IDX
from .data import load_split, load_stats, normalize, weather_missing
from .experiment import host_peak_mib, record_run
from .train import build_model, make_loaders, masked_focal, save_checkpoint, train_epoch, validate


def verify_dataset(data_dir):
    """Check all train and validation tiles in bounded chunks."""
    meta = json.loads((Path(data_dir) / "meta.json").read_text())
    if (set(meta["splits"]) != {"train", "val"} or meta["subset"] is not None
            or any(meta["overlap"].values())):
        raise ValueError("Expected full, disjoint train/validation-only preparation.")
    stats = load_stats(data_dir)
    if (not all(np.isfinite(values).all() for values in stats.values())
            or not (stats["std"] > 0).all() or not (stats["lo"] <= stats["hi"]).all()):
        raise ValueError("Invalid train normalization statistics.")
    report = {"fingerprint": meta["dataset_fingerprint_sha256"]}
    for split, expected in (("train", 14979), ("val", 1877)):
        raw, labels = load_split(split, data_dir)
        if (raw.shape != (expected, N_CHANNELS, SIZE, SIZE) or raw.dtype != np.float32
                or labels.shape != (expected, SIZE, SIZE) or labels.dtype != np.int8):
            raise ValueError(f"Unexpected {split} arrays: {raw.shape}/{raw.dtype}, {labels.shape}/{labels.dtype}")
        missing_count = 0
        for i in range(0, expected, 32):
            x = raw[i:i + 32]
            y = labels[i:i + 32]
            normalized = normalize(x, stats)
            missing = weather_missing(x)
            previous = normalized[:, PREV_FIRE_IDX]
            if (not np.isfinite(normalized).all() or not np.isin(y, (-1, 0, 1)).all()
                    or not np.isin(x[:, PREV_FIRE_IDX], (-1, 0, 1)).all()
                    or not np.array_equal(previous, x[:, PREV_FIRE_IDX] == 1)
                    or not (normalized[:, WEATHER_IDX].transpose(0, 2, 3, 1)[missing] == 0).all()):
                raise ValueError(f"Failed normalized input or label checks for {split} at tile {i}.")
            missing_count += int(missing.sum())
        report[split] = {"x_shape": list(raw.shape), "y_shape": list(labels.shape),
                         "positive": int((labels == 1).sum()), "unknown": int((labels == -1).sum()),
                         "missing_weather_pixels": missing_count, "shards": len(meta["splits"][split]["files"])}
    return report


def probe_workers(cfg):
    """Measure loader startup separately from the next five train batch fetches."""
    timings = {}
    for workers in (0, 2):
        options = {**cfg, "num_workers": workers}
        loader = make_loaders(options, list(range(N_CHANNELS)), torch.device("cuda"), 1)["train"]
        start = time.perf_counter()
        iterator = iter(loader)
        next(iterator)
        startup = time.perf_counter() - start
        samples = []
        for _ in range(5):
            start = time.perf_counter()
            next(iterator)
            samples.append(time.perf_counter() - start)
        timings[str(workers)] = {"startup_seconds": startup,
                                 "steady_median_seconds": statistics.median(samples),
                                 "worker_peak_working_set_mib": [
                                     host_peak_mib(worker.pid) for worker in getattr(iterator, "_workers", ())
                                 ]}
        del iterator, loader
    return timings


def run_smoke(data_dir, workers=0, *, probe=False):
    if not torch.cuda.is_available():
        raise RuntimeError("The real-data smoke test requires CUDA.")
    data_report = verify_dataset(data_dir)
    root = Path("runs/smoke")
    root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="segformer-", dir=root))
    cfg = dict(model="segformer_b0_scratch", device="cuda", data_dir=str(data_dir),
               run_dir=str(run_dir), seed=42, batch_size=32, num_workers=workers,
               crop_size=None, channels=None, amp=False, loss="focal",
               learning_rate=.001, weight_decay=.0001,
               max_optimizer_steps=20, max_validation_batches=5)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    print(json.dumps(data_report), flush=True)
    worker_probe = probe_workers(cfg) if probe else None
    device = torch.device("cuda")
    torch.manual_seed(cfg["seed"])
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    parameter = next(model.parameters())
    initial = parameter.detach().clone()
    counts = {"optimizer_steps": 0, "samples_seen": 0}
    loaders = make_loaders(cfg, list(range(N_CHANNELS)), device, 1)
    loading, steps = [], []
    positives = 0

    def observed_batches(loader, limit):
        nonlocal positives
        before = time.perf_counter()
        iterator = iter(loader)
        for x, y, valid in islice(iterator, limit):
            loading.append(time.perf_counter() - before)
            if (x.shape != (len(x), N_CHANNELS, SIZE, SIZE) or y.shape != (len(x), 1, SIZE, SIZE)
                    or valid.shape != y.shape or valid.dtype != torch.bool
                    or not torch.isfinite(x).all() or not ((y == 0) | ((y == 1) & valid)).all()):
                raise ValueError("Invalid real training batch.")
            positives += int(((y == 1) & valid).sum())
            begin_step = time.perf_counter()
            yield x, y, valid
            torch.cuda.synchronize()
            steps.append(time.perf_counter() - begin_step)
            before = time.perf_counter()

    def check_step(logits, loss, module):
        grads = [p.grad for p in module.parameters() if p.requires_grad]
        if (logits.dtype != torch.float32 or any(grad is None for grad in grads)
                or not torch.stack([torch.isfinite(grad).all() for grad in grads]).all()
                or not torch.isfinite(logits).all() or not torch.isfinite(loss)):
            raise ValueError("Non-finite training logits, loss or gradient.")

    loss = train_epoch(model, observed_batches(loaders.pop("train"), cfg["max_optimizer_steps"]),
                       optimizer, device, False, masked_focal, counts=counts, check_step=check_step)
    if not positives or torch.equal(parameter, initial):
        raise ValueError("Smoke training did not see positive pixels or update the model.")
    path = run_dir / "smoke.pt"
    save_checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not torch.equal(parameter.detach().cpu(), state["model"][next(iter(model.state_dict()))]):
        raise ValueError("Saved smoke weights disagree with the updated model.")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if optimizer.state[parameter]["step"].item() != counts["optimizer_steps"]:
        raise ValueError("Restored optimizer step counter disagrees with the smoke run.")

    _, labels = load_split("val", data_dir)
    val_batches = min(len(loaders["val"]), cfg["max_validation_batches"])
    val_labels = labels[:val_batches * cfg["batch_size"]]
    probabilities, partial_metrics = validate(
        model, islice(loaders.pop("val"), val_batches), val_labels, device, False, masked_focal,
        check_logits=True,
    )
    if not np.isfinite(partial_metrics["loss"]):
        raise ValueError("Non-finite partial validation loss.")
    np.save(run_dir / "partial_val_pred.npy", probabilities.astype(np.float16))
    report = dict(counts, validation_batches=val_batches, validation_tiles=len(val_labels),
                  positive_training_pixels=positives, train_loss=loss, dataset=data_report,
                  first_batch_seconds=loading[0],
                  steady_load_median_seconds=statistics.median(loading[1:] or loading),
                  step_median_seconds=statistics.median(steps),
                  throughput_samples_s=counts["samples_seen"] / (sum(loading) + sum(steps)),
                  parameter_updated=True, finite_logits_losses_gradients=True, worker_probe=worker_probe,
                  checkpoint_restored=True, partial_validation=partial_metrics)
    (run_dir / "smoke_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    entry = record_run(cfg, kind="real_smoke", device=device, amp=False, history=[], best_epoch=None,
                       metrics=partial_metrics, runtime=time.perf_counter() - start,
                       steps=counts["optimizer_steps"], artifacts=("config.yaml", "smoke.pt",
                           "smoke_metrics.json", "partial_val_pred.npy", "provenance.json"),
                       validation_scope="prefix_only", validation_batches=val_batches)
    print(json.dumps({"run": entry, "diagnostics": report}, indent=2), flush=True)
