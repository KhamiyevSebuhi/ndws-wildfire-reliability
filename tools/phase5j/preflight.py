"""Verify the matched archive and run a bounded ResNet18 differential-LR smoke."""
import shutil
import sys
from pathlib import Path

import torch
import torchvision

from src.models.resnet_transfer import IMAGENET_SHA256
from src.train import build_model, build_optimizer
from tools.phase4.preflight import digest
from tools.phase5d.preflight import DATASET, order, read_json, sha256
from tools.phase5f.preflight import config, write_json
from tools.phase5g.preflight import registry
from tools.phase5h.preflight import CONTROL
from tools.phase5i.preflight import smoke, verify_archive

ROOT = Path("runs/phase5j")
CONFIG = Path("configs/phase5j/resnet18_differential.yaml")
STUDY = "phase5j_resnet18_differential"
RATES = {"encoder": .0001, "decoder": .001}


def main():
    prior = read_json(Path("results/phase4_seed42_initialization.json"))
    assert (sys.version.split()[0], str(torch.__version__), torchvision.__version__, torch.version.cuda) == (
        "3.13.14", "2.11.0+cu128", "0.26.0+cu128", "12.8")
    assert torch.cuda.is_available() and torch.cuda.get_device_name() == prior["gpu"]
    assert torch.backends.cudnn.version() == prior["cudnn"]
    assert torch.backends.cudnn.allow_tf32 == prior["cudnn_allow_tf32"]
    assert torch.get_float32_matmul_precision() == prior["matmul_precision"]
    cache = Path(torch.hub.get_dir(), "checkpoints/resnet18-f37072fd.pth")
    assert sha256(cache) == IMAGENET_SHA256 == prior["pretrained_sha256"]
    assert read_json(Path("results/phase5i/status.json"))["status"] == "blocked_by_provenance"
    archive = verify_archive()
    entries = registry()
    assert not any(row.get("study") == STUDY for row in entries)

    ref = config(CONTROL / "config.yaml")
    cfg = config(CONFIG)
    run = Path(cfg["run_dir"])
    assert not run.exists() and not any(row["run_id"] == run.name for row in entries)
    assert cfg == dict(ref, run_dir=run.as_posix(), epochs=11, early_stopping=False,
                       improvement_study=STUDY, encoder_learning_rate=RATES["encoder"],
                       decoder_learning_rate=RATES["decoder"])
    metrics = read_json(CONTROL / "metrics.json")
    assert len(metrics["history"]) == 11 and metrics["best_epoch"] == 5
    assert all(epoch["optimizer_steps"] == 468 for epoch in metrics["history"])
    data = Path(cfg["data_dir"])
    meta = read_json(data / "meta.json")
    assert meta["dataset_fingerprint_sha256"] == DATASET == prior["dataset_fingerprint"]
    assert {k: v["n"] for k, v in meta["splits"].items()} == {"train": 14979, "val": 1877}
    assert meta["subset"] is None and not any(meta["overlap"].values())
    for path, item in read_json(Path("results/phase5a_handoff_receipt.json"))[
            "manifest"]["validation_reconstruction_hashes"].items():
        assert sha256(Path(path)) == item["sha256"], path

    torch.manual_seed(42)
    old = build_model(ref)
    torch.manual_seed(42)
    candidate = build_model(cfg)
    reference_state = old.state_dict()
    candidate_state = candidate.state_dict()
    assert reference_state.keys() == candidate_state.keys()
    assert all(torch.equal(value, candidate_state[name]) for name, value in reference_state.items())
    state_hash = digest(candidate_state)
    expected = prior["initialization"][ref["model"]]
    assert state_hash == expected["state_sha256"]
    encoder = digest({k: v for k, v in candidate_state.items() if k.startswith("encoder.")})
    decoder = digest({k: v for k, v in candidate_state.items() if k.startswith(("decoder.", "head."))})
    assert (encoder, decoder) == (expected["encoder_sha256"], expected["decoder_sha256"])

    optimizer = build_optimizer(candidate, cfg)
    archived_optimizer = build_optimizer(old, ref)
    assert [g["lr"] for g in archived_optimizer.param_groups] == [.001]
    names = {id(p): name for name, p in candidate.named_parameters()}
    assert all(p.requires_grad for p in candidate.parameters())
    seen = []
    groups = []
    for group in optimizer.param_groups:
        group_names = [names[id(p)] for p in group["params"]]
        prefix = ("encoder.",) if group["name"] == "encoder" else ("decoder.", "head.")
        assert all(name.startswith(prefix) for name in group_names)
        assert group["lr"] == RATES[group["name"]] and group["weight_decay"] == .0001
        seen.extend(group_names)
        groups.append(dict(name=group["name"], lr=group["lr"], weight_decay=group["weight_decay"],
                           parameter_names=group_names, parameters=sum(p.numel() for p in group["params"])))
    assert {g["name"] for g in groups} == set(RATES)
    assert len(seen) == len(set(seen)) == len(names)
    assert sum(g["parameters"] for g in groups) == expected["parameters"] == 12505249
    expected_order = [order(ref, epoch) for epoch in range(1, 12)]
    assert expected_order == [order(cfg, epoch) for epoch in range(1, 12)]
    ROOT.mkdir(exist_ok=True)
    write_json(ROOT / "preflight.json", dict(
        dataset_fingerprint=DATASET, archive=archive, config_source_sha256=sha256(CONFIG),
        source_sha256=IMAGENET_SHA256, initial_state_sha256=state_hash, encoder_sha256=encoder,
        decoder_head_sha256=decoder, initial_state_tensor_count=len(candidate_state),
        optimizer_groups=groups, expected_train_order=expected_order, reference_ap=metrics["val"]["auc_pr"],
        environment=dict(python=sys.version.split()[0], torch=str(torch.__version__),
                         torchvision=torchvision.__version__, cuda=torch.version.cuda, gpu=prior["gpu"],
                         cudnn=prior["cudnn"], cudnn_allow_tf32=prior["cudnn_allow_tf32"],
                         matmul_precision=prior["matmul_precision"],
                         disk_free_gib=shutil.disk_usage(".").free / 2**30,
                         gpu_free_gib=torch.cuda.mem_get_info()[0] / 2**30),
    ))
    print(f"Verified 24 archives, {len(candidate_state)} initial tensors and both optimizer partitions.", flush=True)
    evidence = smoke(cfg, "differential", root=ROOT)
    assert {g["name"]: g["lr"] for g in evidence["optimizer_groups"]} == RATES
    write_json(ROOT / "smoke_report.json", evidence)
    print(evidence, flush=True)


if __name__ == "__main__":
    main()
