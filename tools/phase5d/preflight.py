"""Read-only preflight for the preregistered loss screen."""
import ctypes
import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
import yaml

from src.constants import INPUT_CHANNELS
from src.data import load_split
from src.train import build_model, make_loaders, resolve_loss

CONTROL = Path("runs/phase4_unet_focal_fp32_seed42")
DATASET = "22579572b1e1d013130e043df4fd092a015955307b317da7f580a6345b64bc9d"
CONFIGS = sorted(Path("configs/phase5d").glob("l?.yaml"))
LOSSES = ("bce_unweighted", "bce_pos3", "focal_pos3", "bce")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def order(cfg, epoch):
    loader = make_loaders(cfg, list(range(len(INPUT_CHANNELS))), torch.device("cuda"), epoch)["train"]
    assert loader.generator is loader.sampler.generator
    digest = hashlib.sha256()
    seen = 0
    for batch in iter(loader)._sampler_iter:
        for index in batch:
            digest.update(struct.pack("<q", index))
            seen += 1
    assert seen == 14976
    return digest.hexdigest()


def main():
    base = yaml.safe_load((CONTROL / "config.yaml").read_text())
    receipt = read_json(CONTROL / "verification.json")
    for name, expected in receipt["sha256"].items():
        assert sha256(CONTROL / name) == expected, name
    metrics = read_json(CONTROL / "metrics.json")
    history = metrics["history"][:15]
    assert len(history) == 15 and [r["optimizer_steps"] for r in history] == [468] * 15
    best = max(history, key=lambda row: row["val"]["auc_pr"])
    assert best["epoch"] == metrics["best_epoch"] == receipt["best_epoch"] == 13
    registry = [json.loads(line) for line in Path("runs/experiment_registry.jsonl").read_text().splitlines()]
    original = [row for row in registry if row["kind"] == "official" and row["status"] == "completed"]
    assert len(original) == len({row["run_id"] for row in original}) == 15
    provenance = read_json(CONTROL / "provenance.json")
    assert [row for row in original if row["run_id"] == CONTROL.name] == [provenance]
    assert provenance["dataset_fingerprint"] == DATASET and base["loss"] == "focal"
    meta = read_json(Path(base["data_dir"], "meta.json"))
    assert meta["dataset_fingerprint_sha256"] == DATASET
    assert {k: v["n"] for k, v in meta["splits"].items()} == {"train": 14979, "val": 1877}
    assert not any(meta["overlap"].values())
    _, labels = load_split("train", base["data_dir"])
    assert (np.count_nonzero(labels == 1), np.count_nonzero(labels == 0)) == (658270, 59254803)
    assert torch.cuda.is_available() and "5060 Laptop" in torch.cuda.get_device_name()
    assert torch.__version__ == "2.11.0+cu128" and torchvision.__version__ == "0.26.0+cu128"
    policy = read_json(Path("results/phase4_seed42_initialization.json"))
    assert torch.backends.cudnn.allow_tf32 == policy["cudnn_allow_tf32"]
    assert torch.get_float32_matmul_precision() == policy["matmul_precision"]
    assert torch.backends.cudnn.version() == policy["cudnn"]
    memory = (ctypes.c_ulonglong * 8)()
    memory[0] = ctypes.sizeof(memory)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    disk_free = shutil.disk_usage(".").free / 2**30
    gpu_free = torch.cuda.mem_get_info()[0] / 2**30
    assert disk_free > 2 and memory[2] / 2**30 > 2 and gpu_free > 3, (disk_free, memory[2] / 2**30, gpu_free)
    initial = set()
    assert len(CONFIGS) == 4
    for path, loss, expected_weight in zip(CONFIGS, LOSSES, (1, 3, 3, 59254803 / 658270)):
        cfg = yaml.safe_load(path.read_text())
        run = Path(cfg["run_dir"])
        assert cfg == dict(base, loss=loss, run_dir=str(run.as_posix()), epochs=15,
                           early_stopping=False, improvement_study="phase5d_loss_screen")
        assert not run.exists() or not any(run.iterdir()), run
        assert not any(r["run_id"] == run.name for r in registry)
        torch.manual_seed(42)
        model = build_model(cfg)
        digest = hashlib.sha256()
        for name, tensor in model.state_dict().items():
            digest.update(name.encode())
            digest.update(tensor.numpy().tobytes())
        initial.add(digest.hexdigest())
        fn, weight = resolve_loss(cfg, torch.device("cuda"))
        assert weight == expected_weight
        z = torch.tensor([1000., -1000., 0.], device="cuda", requires_grad=True)
        val = fn(z, torch.tensor([0., 1., float("nan")], device="cuda"),
                 torch.tensor([True, True, False], device="cuda"))
        val.backward()
        assert torch.isfinite(val) and torch.isfinite(z.grad).all()
    assert len(initial) == 1
    result = dict(dataset_fingerprint=DATASET, original_runs=len(original), control_ap=best["val"]["auc_pr"],
                  control_best_epoch=13, initial_state_sha256=initial.pop(), disk_free_gib=disk_free,
                  host_available_gib=memory[2] / 2**30, gpu_free_gib=gpu_free, python=sys.version.split()[0],
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), torchvision=torchvision.__version__,
                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  expected_train_order=[order(base, epoch) for epoch in range(1, 16)])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
