"""Archive checks, matched initialization and bounded NDWS smoke for Phase 5H."""
import ctypes
import json
import shutil
import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import SequentialSampler

from src.constants import N_CHANNELS
from src.data import load_split
from src.experiment import host_peak_mib
from src.train import build_model, build_optimizer, make_loaders, masked_focal, save_checkpoint, train_epoch, validate
from tools.phase4.preflight import digest
from tools.phase5d.preflight import DATASET, order, read_json, sha256
from tools.phase5f.preflight import config, write_json
from tools.phase5g.preflight import registry, verify_archives

ROOT = Path("runs/phase5h")
CONTROL = Path("runs/phase4_resnet18_unet_pretrained_focal_fp32_seed42")
CONFIG = Path("configs/phase5h/hybrid.yaml")
STUDY = "phase5h_hybrid"


def archives():
    entries = registry()
    records = verify_archives(entries)
    for item in entries:
        if item.get("study") != "phase5g_segformer_replication":
            continue
        assert item["status"] == "completed" and item["dataset_fingerprint"] == DATASET
        run = Path(item["artifacts"]["best.pt"]).parent
        assert item == read_json(run / "provenance.json")
        source = Path("results/phase5g") / f"{run.name}_verification.json"
        receipt = read_json(source)
        assert receipt["verified"] and receipt["run_id"] == item["run_id"]
        for name, expected in receipt["sha256"].items():
            assert sha256(run / name) == expected, (run, name)
        records.append(dict(run_id=item["run_id"], receipt=source.as_posix(), sha256=receipt["sha256"]))
    assert len(records) == len({r["run_id"] for r in records}) == 23
    return {r["run_id"]: r["sha256"] for r in records}


def preflight():
    archive = archives()
    prior = read_json(Path("results/phase4_seed42_initialization.json"))
    assert (sys.version.split()[0], str(torch.__version__), torchvision.__version__, torch.version.cuda) == (
        "3.13.14", "2.11.0+cu128", "0.26.0+cu128", "12.8")
    assert torch.cuda.is_available() and torch.cuda.get_device_name() == prior["gpu"]
    assert torch.backends.cudnn.version() == prior["cudnn"]
    assert torch.backends.cudnn.allow_tf32 == prior["cudnn_allow_tf32"]
    assert torch.get_float32_matmul_precision() == prior["matmul_precision"]
    cache = Path(torch.hub.get_dir(), "checkpoints/resnet18-f37072fd.pth")
    assert sha256(cache) == prior["pretrained_sha256"]
    ref = config(CONTROL / "config.yaml")
    cfg = config(CONFIG)
    arm = Path(cfg["run_dir"])
    assert not arm.exists() and not any(row["run_id"] == arm.name for row in registry())
    assert cfg == dict(ref, model="resnet18_hybrid_unet", run_dir=arm.as_posix(), epochs=11,
                       early_stopping=False, improvement_study=STUDY)
    data = Path(cfg["data_dir"])
    meta = read_json(data / "meta.json")
    assert meta["dataset_fingerprint_sha256"] == prior["dataset_fingerprint"] == DATASET
    assert {k: v["n"] for k, v in meta["splits"].items()} == {"train": 14979, "val": 1877}
    assert meta["subset"] is None and not any(meta["overlap"].values())
    manifest = read_json(Path("results/phase5a_handoff_receipt.json"))["manifest"]
    for path, item in manifest["validation_reconstruction_hashes"].items():
        assert sha256(Path(path)) == item["sha256"], path
    metrics = read_json(CONTROL / "metrics.json")
    assert len(metrics["history"]) == 11 and all(r["optimizer_steps"] == 468 for r in metrics["history"])
    assert metrics["best_epoch"] == 5

    torch.manual_seed(42)
    control = build_model(ref)
    torch.manual_seed(42)
    model = build_model(cfg)
    old, new = control.state_dict(), model.state_dict()
    expected_initial = prior["initialization"][ref["model"]]
    assert all(torch.equal(v, new[k]) for k, v in old.items())
    assert digest(old) == expected_initial["state_sha256"]
    enc = digest({k: v for k, v in old.items() if k.startswith("encoder.")})
    dec = digest({k: v for k, v in old.items() if k.startswith(("decoder.", "head."))})
    assert (enc, dec) == (expected_initial["encoder_sha256"], expected_initial["decoder_sha256"])
    extra = {k: p.numel() for k, p in model.named_parameters() if k not in old}
    assert set(extra) == new.keys() - old.keys()
    assert all(p.requires_grad for p in model.parameters())
    total = sum(p.numel() for p in model.parameters())
    assert total == 12505249 + sum(extra.values()) == 12641185
    memory = (ctypes.c_ulonglong * 8)()
    memory[0] = ctypes.sizeof(memory)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    host_free = memory[2] / 2**30
    disk_free = shutil.disk_usage(".").free / 2**30
    gpu_free = torch.cuda.mem_get_info()[0] / 2**30
    assert host_free > 2 and disk_free > 2 and gpu_free > 3, (host_free, disk_free, gpu_free)
    ROOT.mkdir(exist_ok=True)
    write_json(ROOT / "preflight.json", dict(
        fingerprint=DATASET, archive=archive, config_source_sha256=sha256(CONFIG),
        reference_state_sha256=digest(old), hybrid_state_sha256=digest(new),
        shared_encoder_sha256=enc, shared_decoder_sha256=dec, shared_tensors=len(old),
        pretrained_source_sha256=prior["pretrained_sha256"], new_parameters=extra, parameters=total,
        position_sha256=digest({"position": model.skip_refinement.position.detach()}),
        position_initialization="normal, std=0.02", residual_scale=.1,
        expected_train_order=[order(ref, i) for i in range(1, 12)],
        environment=dict(python=sys.version.split()[0], torch=str(torch.__version__),
                         torchvision=torchvision.__version__, cuda=torch.version.cuda, gpu=prior["gpu"],
                         cudnn=prior["cudnn"], cudnn_allow_tf32=prior["cudnn_allow_tf32"],
                         matmul_precision=prior["matmul_precision"], host_free_gib=host_free,
                         disk_free_gib=disk_free, gpu_free_gib=gpu_free)))
    print(f"Verified 23 archives, {len(old)} shared state tensors and {total:,} hybrid parameters.", flush=True)
    return cfg


def smoke(cfg):
    run = ROOT / "smoke"
    run.mkdir()
    device = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    parts = dict(encoder=model.encoder.conv1.weight, decoder=model.head.weight,
                 attention=model.skip_refinement.attention.in_proj_weight,
                 local=model.skip_refinement.local[0].weight, position=model.skip_refinement.position)
    initial = {k: p.detach().clone() for k, p in parts.items()}
    counts = {"optimizer_steps": 0, "samples_seen": 0}
    loaders = make_loaders(cfg, list(range(N_CHANNELS)), device, 1)
    positives = invalid = 0

    def batches():
        nonlocal positives, invalid
        for x, y, valid in islice(loaders["train"], 8):
            assert x.shape == (32, 12, 64, 64) and x.dtype == torch.float32 and torch.isfinite(x).all()
            assert y.shape == valid.shape == (32, 1, 64, 64) and valid.dtype == torch.bool
            assert ((y == 0) | ((y == 1) & valid)).all()
            positives += int(y.sum())
            invalid += int((~valid).sum())
            yield x, y, valid

    def check_step(logits, loss, module):
        assert logits.shape == (32, 1, 64, 64) and logits.dtype == torch.float32
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None for g in grads)
        assert torch.stack([torch.isfinite(g).all() for g in grads]).all()
        assert torch.stack([(p.grad != 0).any() for p in parts.values()]).all()

    start = time.perf_counter()
    loss = train_epoch(model, batches(), optimizer, device, False, masked_focal, counts=counts, check_step=check_step)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    assert counts["optimizer_steps"] == 8 and positives and invalid and np.isfinite(loss)
    changes = {k: bool(torch.isfinite(p).all() and not torch.equal(p, initial[k])) for k, p in parts.items()}
    assert all(changes.values())
    path = run / "smoke.pt"
    save_checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    restored = build_model(cfg, restore=True)
    restored.load_state_dict(saved["model"], strict=True)
    restored.to(device)
    opt = build_optimizer(restored, cfg)
    opt.load_state_dict(saved["optimizer"])
    assert all(int(s["step"].item()) == 8 for s in opt.state.values())
    _, labels = load_split("val", cfg["data_dir"])
    loader = loaders["val"]
    assert isinstance(loader.sampler, SequentialSampler) and not loader.drop_last
    x, y, valid = loader.dataset[0]
    np.testing.assert_array_equal(y[0].numpy(), labels[0] == 1)
    np.testing.assert_array_equal(valid[0].numpy(), labels[0] != -1)
    model.eval()
    restored.eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(x[None].to(device)), restored(x[None].to(device)), rtol=0, atol=0)
    probs, val = validate(restored, islice(loader, 2), labels[:64], device, False, masked_focal, check_logits=True)
    assert probs.shape == (64, 64, 64) and np.isfinite(val["loss"])
    report = dict(**counts, training_loop_seconds=elapsed, tiles_per_second=counts["samples_seen"] / elapsed,
                  timing_includes_gradient_checks=True, validation_batches=2, validation_scope="prefix_only",
                  valid_positive_training_pixels=positives, invalid_training_pixels=invalid,
                  finite_logits_loss_gradients=True, changed_parameters=changes, checkpoint_restored=True,
                  train_loss=loss, val_loss=val["loss"], peak_host_working_set_mib=host_peak_mib(),
                  peak_gpu_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_gpu_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    write_json(run / "report.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    smoke(preflight())
