"""Check the seed-42 protocol and fingerprint the initial model groups."""
import ctypes
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
import torchvision
import yaml

from src.train import build_model


def digest(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        result.update(name.encode())
        result.update(str(value.dtype).encode())
        result.update(str(tuple(value.shape)).encode())
        result.update(value.numpy().tobytes())
    return result.hexdigest()


def main():
    configs = Path("configs/phase4")
    ref_run = Path("runs/phase4_segformer_focal_fp32_seed42")
    reference = yaml.safe_load((ref_run / "config.yaml").read_text())
    registry = [json.loads(line) for line in Path("runs/experiment_registry.jsonl").read_text().splitlines()]
    provenance = json.loads((ref_run / "provenance.json").read_text())
    assert [row for row in registry if row["run_id"] == ref_run.name] == [provenance]
    expected = "22579572b1e1d013130e043df4fd092a015955307b317da7f580a6345b64bc9d"
    meta = json.loads(Path("data/processed/meta.json").read_text())
    assert meta["dataset_fingerprint_sha256"] == provenance["dataset_fingerprint"] == expected
    assert {key: split["n"] for key, split in meta["splits"].items()} == {"train": 14979, "val": 1877}
    assert reference["loss"] == "focal" and reference["amp"] is False
    assert torch.cuda.is_available()
    assert (sys.version.split()[0], torch.__version__, torchvision.__version__, torch.version.cuda) == (
        "3.13.14", "2.11.0+cu128", "0.26.0+cu128", "12.8")
    assert "RTX 5060 Laptop GPU" in torch.cuda.get_device_name()
    assert torch.backends.cudnn.allow_tf32 and torch.get_float32_matmul_precision() == "highest"
    cache = Path(".torch-cache/hub/checkpoints/resnet18-f37072fd.pth")
    with cache.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    assert checksum == "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    info = {
        "dataset_fingerprint": expected, "pretrained_sha256": checksum,
        "torch": str(torch.__version__), "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(), "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "disk_free_gib": shutil.disk_usage(".").free / 2**30,
        "initialization": {},
    }
    memory = (ctypes.c_uint64 * 8)()
    memory[0] = 64
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    info["available_ram_gib"] = memory[2] / 2**30
    info["total_ram_gib"] = memory[1] / 2**30
    rows = info["initialization"]
    for name in ("unet", "segformer", "resnet18_unet_scratch",
                 "resnet18_unet_pretrained", "resnet18_unet_frozen"):
        cfg = yaml.safe_load((configs / f"{name}_focal_fp32.yaml").read_text())
        keys = {"model", "run_dir", "features"}
        assert {k: v for k, v in cfg.items() if k not in keys} == {
            k: v for k, v in reference.items() if k not in keys}
        assert cfg.get("features") == ([32, 64, 128, 256] if name == "unet" else None)
        run = Path(cfg["run_dir"])
        if name != "segformer":
            assert not run.exists() or not any(run.iterdir()), run
            assert all(row["run_id"] != run.name for row in registry), run
        torch.manual_seed(42)
        model = build_model(cfg)
        state = model.state_dict()
        frozen = {k for k, p in model.named_parameters() if not p.requires_grad}
        row = {"run": run.name, "state_sha256": digest(state),
               "parameters": sum(p.numel() for p in model.parameters()),
               "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
        if name.startswith("resnet"):
            row.update(
                shapes_sha256=hashlib.sha256(json.dumps(
                    {k: list(v.shape) for k, v in state.items()}, sort_keys=True).encode()).hexdigest(),
                decoder_sha256=digest({k: v for k, v in state.items() if k.startswith(("decoder.", "head."))}),
                encoder_sha256=digest({k: v for k, v in state.items() if k.startswith("encoder.")}),
            )
            assert row["parameters"] == 12505249
        if name.endswith("_frozen"):
            assert row["trainable"] == 11831713 and row["parameters"] - row["trainable"] == 673536
            assert frozen == {k for k, _ in model.named_parameters()
                              if k.startswith(("encoder.layer1.", "encoder.layer2."))}
            model.train()
            assert not model.encoder.layer1.training and not model.encoder.layer2.training
            row["frozen_state_sha256"] = digest({
                k: v for k, v in state.items() if k.startswith(("encoder.layer1.", "encoder.layer2."))})
        else:
            assert not frozen
        rows[name] = row
    c, d, e = [rows["resnet18_unet_" + mode] for mode in ("scratch", "pretrained", "frozen")]
    assert c["shapes_sha256"] == d["shapes_sha256"] == e["shapes_sha256"]
    assert c["decoder_sha256"] == d["decoder_sha256"] == e["decoder_sha256"]
    assert d["state_sha256"] == e["state_sha256"] and c["encoder_sha256"] != d["encoder_sha256"]
    print(json.dumps(info, indent=2))
    Path("results/phase4_seed42_initialization.json").write_bytes(
        (json.dumps(info, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
