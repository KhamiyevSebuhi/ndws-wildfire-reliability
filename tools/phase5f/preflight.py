"""Preflight and bounded real-data smoke checks for the Phase 5F arms."""
import json
import shutil
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torchvision
import yaml
from torch.utils.data import SequentialSampler

from src.constants import N_CHANNELS
from src.data import load_split
from src.models.resnet_unet import adapt_input_weight
from src.models.segformer import MIT_B0_CACHE, MIT_B0_REVISION, MIT_B0_SHA256, MIT_B0_STEM
from src.train import build_model, build_optimizer, make_loaders, masked_focal, save_checkpoint, train_epoch, validate
from tools.phase4.preflight import digest
from tools.phase5d.preflight import DATASET, order, read_json, sha256

ROOT = Path("runs/phase5f")
CONTROL = Path("runs/phase4_segformer_focal_fp32_seed42")
CONFIGS = [Path(f"configs/phase5f/a{i}.yaml") for i in (1, 2)]


def config(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def preflight():
    previous = read_json(Path("results/phase4_seed42_initialization.json"))
    assert (sys.version.split()[0], str(torch.__version__), torchvision.__version__, torch.version.cuda) == (
        "3.13.14", "2.11.0+cu128", "0.26.0+cu128", "12.8")
    assert torch.cuda.get_device_name() == previous["gpu"]
    assert torch.backends.cudnn.version() == previous["cudnn"]
    assert torch.backends.cudnn.allow_tf32 == previous["cudnn_allow_tf32"]
    assert torch.get_float32_matmul_precision() == previous["matmul_precision"]
    receipt = read_json(CONTROL / "verification.json")
    for filename, expected in receipt["sha256"].items():
        assert sha256(CONTROL / filename) == expected, filename
    reference = config(CONTROL / "config.yaml")
    meta = read_json(Path(reference["data_dir"], "meta.json"))
    assert meta["dataset_fingerprint_sha256"] == DATASET
    assert {k: v["n"] for k, v in meta["splits"].items()} == {"train": 14979, "val": 1877}
    assert meta["subset"] is None and not any(meta["overlap"].values())
    data_receipt = read_json(Path("results/phase5a_handoff_receipt.json"))["manifest"]
    for path, item in data_receipt["validation_reconstruction_hashes"].items():
        assert sha256(Path(path)) == item["sha256"], path
    inventory = [json.loads(line) for line in Path("runs/experiment_registry.jsonl").read_text().splitlines()]
    assert sum(row["kind"] == "official" and row["status"] == "completed" for row in inventory) == 15
    assert sum(row.get("study") == "phase5d_loss_screen" and row["status"] == "completed" for row in inventory) == 4
    assert MIT_B0_CACHE.stat().st_size == 14380029 and sha256(MIT_B0_CACHE) == MIT_B0_SHA256
    upstream_config = MIT_B0_CACHE.with_name("config.json")
    config_hash = sha256(upstream_config)
    assert config_hash == "99388a06b9956e985c82872812630fcc7fd23cb8aa24138db52f088aa29e679c"
    source = torch.load(MIT_B0_CACHE, map_location="cpu", weights_only=True)

    torch.manual_seed(42)
    scratch = build_model(reference)
    scratch_digest = digest(scratch.state_dict())
    assert scratch_digest == previous["initialization"]["segformer"]["state_sha256"]
    scratch_decoder = digest(scratch.model.decode_head.state_dict())
    source_config = read_json(upstream_config)
    for key in ("depths", "hidden_sizes", "num_attention_heads", "sr_ratios", "patch_sizes", "strides"):
        assert source_config[key] == getattr(scratch.model.config, key)
    assert source_config["num_channels"] == 3 and source_config["architectures"] == ["SegformerForImageClassification"]

    arms = []
    for idx, path in enumerate(CONFIGS):
        cfg = config(path)
        arm = Path(cfg["run_dir"])
        assert not arm.exists() and not any(row["run_id"] == arm.name for row in inventory)
        expected = dict(reference, model="segformer_b0_pretrained", run_dir=arm.as_posix(),
                        early_stopping=False, improvement_study="phase5f_pretrained_segformer")
        if idx == 1:
            expected.update(encoder_learning_rate=.0001, decoder_learning_rate=.001)
        assert cfg == expected
        torch.manual_seed(42)
        model = build_model(cfg)
        encoder = model.model.segformer.state_dict()
        assert len(encoder) == 192 and len(source) == 194
        assert [k for k in encoder if source["segformer." + k].shape != encoder[k].shape] == [MIT_B0_STEM]
        for name, final in encoder.items():
            original = source["segformer." + name]
            if name == MIT_B0_STEM:
                original = adapt_input_weight(original)
            assert torch.equal(final, original), name
        assert digest(model.model.decode_head.state_dict()) == scratch_decoder
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 3_728_513
        optimizer = build_optimizer(model, cfg)
        groups = [{"name": g.get("name", "shared"), "lr": g["lr"], "weight_decay": g["weight_decay"],
                   "tensor_count": len(g["params"])} for g in optimizer.param_groups]
        assert [g["lr"] for g in groups] == ([.001] if idx == 0 else [.0001, .001])
        arms.append(dict(run_id=arm.name, config_sha256=sha256(path), groups=groups,
                         state_sha256=digest(model.state_dict()), encoder_sha256=digest(encoder),
                         decoder_sha256=scratch_decoder))
    assert arms[0]["state_sha256"] == arms[1]["state_sha256"]
    expected_order = [order(reference, epoch) for epoch in range(1, 31)]
    ROOT.mkdir(parents=True, exist_ok=True)
    write_json(ROOT / "preflight.json", dict(
        dataset_fingerprint=DATASET, checkpoint_sha256=MIT_B0_SHA256, config_metadata_sha256=config_hash,
        source_revision=MIT_B0_REVISION, encoder_tensors=192, source_classifier_tensors_discarded=2,
        adapted_tensor=MIT_B0_STEM, scratch_state_sha256=scratch_digest,
        scratch_decoder_sha256=scratch_decoder, expected_train_order=expected_order, arms=arms,
        environment=dict(python=sys.version.split()[0], torch=str(torch.__version__),
                         torchvision=torchvision.__version__, cuda=torch.version.cuda, gpu=previous["gpu"],
                         cudnn=previous["cudnn"], cudnn_allow_tf32=previous["cudnn_allow_tf32"],
                         matmul_precision=previous["matmul_precision"],
                         disk_free_gib=shutil.disk_usage(".").free / 2**30,
                         cuda_free_gib=torch.cuda.mem_get_info()[0] / 2**30)))
    print("Preflight: official 194 tensors and all 192 encoder mappings verified; same archived decoder and A1/A2 state.", flush=True)


def smoke():
    cfg = config(CONFIGS[1])
    run = ROOT / "smoke"
    run.mkdir()
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    initial = [p.detach().clone() for p in (next(model.model.segformer.parameters()),
                                             model.model.decode_head.classifier.weight)]
    loaders = make_loaders(cfg, list(range(N_CHANNELS)), device, 1)
    assert isinstance(loaders["val"].sampler, SequentialSampler)
    counts = {"optimizer_steps": 0, "samples_seen": 0}
    positive = unknown = 0

    def batches():
        nonlocal positive, unknown
        for x, y, valid in islice(loaders["train"], 8):
            assert x.shape == (32, 12, 64, 64) and x.dtype == torch.float32
            assert y.shape == valid.shape == (32, 1, 64, 64)
            assert torch.isfinite(x).all() and valid.dtype == torch.bool
            assert ((y == 0) | ((y == 1) & valid)).all()
            positive += int(y.sum())
            unknown += int((~valid).sum())
            yield x, y, valid

    def check_step(logits, loss, module):
        assert logits.shape == (32, 1, 64, 64) and logits.dtype == torch.float32
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None for g in grads)
        assert torch.stack([torch.isfinite(g).all() for g in grads]).all()
        for submodule in (module.model.segformer, module.model.decode_head):
            assert torch.stack([(p.grad != 0).any() for p in submodule.parameters()]).any()

    train_loss = train_epoch(model, batches(), optimizer, device, False, masked_focal,
                             counts=counts, check_step=check_step)
    assert counts["optimizer_steps"] == 8 and positive and unknown and np.isfinite(train_loss)
    updated = (next(model.model.segformer.parameters()), model.model.decode_head.classifier.weight)
    assert all(not torch.equal(p, other) and torch.isfinite(p).all() for p, other in zip(updated, initial))
    save_checkpoint(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), run / "smoke.pt")
    saved = torch.load(run / "smoke.pt", map_location="cpu", weights_only=True)
    new_model = build_model(cfg, restore=True).to(device)
    new_optimizer = build_optimizer(new_model, cfg)
    new_model.load_state_dict(saved["model"], strict=True)
    new_optimizer.load_state_dict(saved["optimizer"])
    assert [(g["name"], g["lr"]) for g in new_optimizer.param_groups] == [
        ("encoder", .0001), ("decoder", .001)]
    assert all(int(s["step"].item()) == 8 for s in new_optimizer.state.values())
    _, labels = load_split("val", cfg["data_dir"])
    inputs, target, valid = loaders["val"].dataset[0]
    np.testing.assert_array_equal(target[0].numpy(), labels[0] == 1)
    np.testing.assert_array_equal(valid[0].numpy(), labels[0] != -1)
    for model_instance in (model, new_model):
        model_instance.eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(inputs[None].to(device)), new_model(inputs[None].to(device)), rtol=0, atol=0)
    scores, metrics = validate(new_model, islice(loaders["val"], 2), labels[:64], device, False,
                               masked_focal, check_logits=True)
    assert scores.shape == (64, 64, 64) and np.isfinite(metrics["loss"])
    report = dict(**counts, validation_batches=2, scope="validation_prefix_only",
                  positives=positive, invalid_pixels=unknown, train_loss=train_loss,
                  validation_loss=metrics["loss"], finite_logits_loss_gradients=True,
                  encoder_updated=True, decoder_updated=True, checkpoint_round_trip=True,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    write_json(run / "report.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    preflight()
    smoke()
