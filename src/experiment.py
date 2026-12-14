"""Local run provenance and resource measurements."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch

from .models.resnet_transfer import BODY_SOURCES, SENTINEL_REVISION, checkpoint_spec


def host_peak_mib(pid=None):
    """Peak resident memory of this process. Windows workers are excluded."""
    if os.name == "nt":
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak_working", "working", "peak_paged", "paged", "peak_nonpaged",
                    "nonpaged", "pagefile", "peak_pagefile",
                )
            ]

        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        ctypes.windll.kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = (ctypes.windll.kernel32.GetCurrentProcess() if pid is None else
                  ctypes.windll.kernel32.OpenProcess(0x1010, False, pid))
        if not handle:
            return None
        try:
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.c_void_p(handle), ctypes.byref(counters), counters.size,
            )
        finally:
            if pid is not None:
                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(handle))
        return counters.peak_working / 2**20 if ok else None
    if pid is not None:
        return None
    import resource
    import sys
    divisor = 2**20 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def record_run(cfg, *, kind, device, amp, history, best_epoch, metrics, runtime,
               steps, artifacts, **extra):
    """Write one registry entry and a copy alongside the run artifacts."""
    run_dir = Path(cfg["run_dir"])
    meta_path = Path(cfg["data_dir"]) / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = cfg.get("model", "unet")
    if model in BODY_SOURCES:
        _, checksum = checkpoint_spec(model)
        extra.update(source_sha256=checksum)
        if BODY_SOURCES[model] == "ssl4eo_s12_sentinel2_l1c_moco_body":
            extra.update(source_model="torchgeo/resnet18_sentinel2_all_moco", source_revision=SENTINEL_REVISION)
        else:
            extra.update(source_model="torchvision/resnet18 IMAGENET1K_V1")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    git_dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True,
    ).strip())
    entry = dict(
        run_id=run_dir.name, kind=kind, status="completed", architecture=model,
        initialization=BODY_SOURCES.get(model, "imagenet1k_v1" if model.endswith(("_pretrained", "_frozen"))
                                       or model == "resnet18_hybrid_unet" else "scratch"),
        frozen=["encoder.layer1", "encoder.layer2"] if model.endswith("_frozen") else [],
        seed=cfg["seed"], loss=cfg.get("loss", "bce"), precision="bf16" if amp else "fp32",
        dataset_fingerprint=meta["dataset_fingerprint_sha256"], code_commit=commit,
        tracked_code_dirty=git_dirty,
        config_fingerprint=hashlib.sha256((run_dir / "config.yaml").read_bytes()).hexdigest(),
        epochs_completed=len(history), optimizer_steps=steps, best_epoch=best_epoch,
        validation=metrics, runtime_seconds=runtime, device=str(device),
        torch_version=str(torch.__version__), host_peak_working_set_mib=host_peak_mib(),
        peak_allocated_gpu_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        peak_reserved_gpu_mib=torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else None,
        artifacts={name: str(run_dir / name) for name in artifacts}, **extra,
    )
    (run_dir / "provenance.json").write_text(json.dumps(entry, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    registry = Path("runs/experiment_registry.jsonl")
    registry.parent.mkdir(exist_ok=True)
    with registry.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, allow_nan=False) + "\n")
    return entry
