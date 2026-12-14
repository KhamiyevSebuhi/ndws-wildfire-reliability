"""Verify the official run against the ordered validation split and best weights."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import SequentialSampler

sys.path.insert(0, os.getcwd())
from src.constants import INPUT_CHANNELS
from src.data import load_split
from src.metrics import compute_metrics
from src.train import build_model, make_loaders, masked_focal, validate


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("config", type=Path)
parser.add_argument("--check-existing", action="store_true")
args = parser.parse_args()
run = args.run
paths = ("config.yaml", "best.pt", "last.pt", "metrics.json", "val_pred.npy",
         "provenance.json", "epoch_telemetry.jsonl")
hashes = {}
for name in paths:
    with (run / name).open("rb") as stream:
        hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
cfg = yaml.safe_load((run / "config.yaml").read_text())
metrics = json.loads((run / "metrics.json").read_text())
provenance = json.loads((run / "provenance.json").read_text())
telemetry = [json.loads(line) for line in (run / "epoch_telemetry.jsonl").read_text().splitlines()]
registry = [json.loads(line) for line in Path("runs/experiment_registry.jsonl").read_text().splitlines()]
assert [row for row in registry if row["run_id"] == run.name] == [provenance]
assert provenance["kind"] == "official" and provenance["status"] == "completed"
assert not provenance["resumed"] and not provenance["tracked_code_dirty"]
assert provenance["config_fingerprint"] == hashes["config.yaml"]
expected_cfg = yaml.safe_load(args.config.read_text())
assert cfg == expected_cfg and cfg["amp"] is False
assert [row["epoch"] for row in telemetry] == list(range(1, len(telemetry) + 1))
assert len(telemetry) == len(metrics["history"]) == provenance["epochs_completed"]
assert sum(row["optimizer_steps"] for row in telemetry) == provenance["optimizer_steps"]
for row, record in zip(telemetry, metrics["history"]):
    assert all(row[key] == value for key, value in record.items())
best = max(metrics["history"], key=lambda row: row["val"]["auc_pr"])
assert best["epoch"] == metrics["best_epoch"] == provenance["best_epoch"]
last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
assert last["history"] == metrics["history"] and last["best_epoch"] == best["epoch"]
assert last["config"] == cfg and "optimizer" in last and "torch_rng" in last and "cuda_rng" in last
assert all(int(state["step"].item()) == provenance["optimizer_steps"] for state in last["optimizer"]["state"].values())
policy = build_model(cfg, restore=True)
parameters = list(policy.parameters())
trainable = [p for p in parameters if p.requires_grad]
ids = [i for group in last["optimizer"]["param_groups"] for i in group["params"]]
assert len(ids) == len(trainable) == len(last["optimizer"]["state"])
for identifier, param in zip(ids, trainable):
    assert last["optimizer"]["state"][identifier]["exp_avg"].shape == param.shape
best_state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
frozen_verified = None
if cfg["model"] == "resnet18_unet_frozen":
    torch.manual_seed(cfg["seed"])
    initial = build_model(cfg)
    assert {name for name, p in initial.named_parameters() if not p.requires_grad} == {
        name for name, _ in initial.named_parameters()
        if name.startswith(("encoder.layer1.", "encoder.layer2."))
    }
    initial.eval()
    initial.train()
    assert not initial.encoder.layer1.training and not initial.encoder.layer2.training
    assert initial.encoder.conv1.weight.requires_grad
    frozen = {name: value for name, value in initial.state_dict().items()
              if name.startswith(("encoder.layer1.", "encoder.layer2."))}
    for name, value in frozen.items():
        assert torch.equal(value, best_state[name]), name
        assert torch.equal(value, last["model"][name]), name
    frozen_verified = len(frozen)
del last

device = torch.device("cuda")
model = build_model(cfg, restore=True).to(device)
model.load_state_dict(best_state)
_, labels = load_split("val", cfg["data_dir"])
loader = make_loaders(cfg, list(range(len(INPUT_CHANNELS))), device, best["epoch"])["val"]
assert isinstance(loader.sampler, SequentialSampler) and not loader.drop_last
assert len(loader.dataset) == len(labels) == 1877
for index in (0, 938, 1876):
    _, target, valid = loader.dataset[index]
    np.testing.assert_array_equal(target.numpy()[0], labels[index] == 1)
    np.testing.assert_array_equal(valid.numpy()[0], labels[index] != -1)
full, evaluated = validate(model, loader, labels, device, False, masked_focal, check_logits=True)
for key, value in evaluated.items():
    assert math.isclose(value, metrics["val"][key], abs_tol=1e-7), (key, value, metrics["val"][key])
assert metrics["val"] == provenance["validation"]
archived = np.load(run / "val_pred.npy", mmap_mode="r")
assert archived.shape == (1877, 64, 64) and archived.dtype == np.float16
assert np.isfinite(archived).all() and 0 <= archived.min() <= archived.max() <= 1
np.testing.assert_array_equal(archived, full.astype(np.float16))
quantized = compute_metrics(archived, labels, threshold=.5)
epochs = len(telemetry)
tiles = sum(row["samples_seen"] for row in telemetry)
def average(key):
    return sum(row[key] for row in telemetry) / epochs

timing = {
    "mean_epoch_seconds": average("epoch_seconds"),
    "min_epoch_seconds": min(row["epoch_seconds"] for row in telemetry),
    "max_epoch_seconds": max(row["epoch_seconds"] for row in telemetry),
    "mean_loader_setup_and_train_fetch_seconds": average("loader_setup_seconds") + average("loader_fetch_seconds"),
    "mean_train_compute_transfer_and_sync_seconds": average("train_seconds") - average("loader_fetch_seconds"),
    "mean_validation_seconds": average("validation_seconds"),
    "mean_checkpoint_seconds": average("checkpoint_seconds"),
    "training_loop_tiles_s": tiles / sum(row["train_seconds"] for row in telemetry),
    "end_to_end_tiles_s": tiles / provenance["runtime_seconds"],
    "training_tiles_processed": tiles,
}
receipt = {
    "run_id": run.name,
    "verified": True,
    "parameters": sum(p.numel() for p in parameters),
    "trainable_parameters": sum(p.numel() for p in trainable),
    "optimizer_parameter_count_verified": len(ids),
    "frozen_parameters_and_buffers_verified": frozen_verified,
    "best_epoch": best["epoch"],
    "sampler": "sequential",
    "prediction_shape": list(archived.shape),
    "prediction_dtype": str(archived.dtype),
    "prediction_min": float(archived.min()),
    "prediction_max": float(archived.max()),
    "exact_match_to_reexported_best_checkpoint": True,
    "float32_evaluation": evaluated,
    "float16_export_evaluation": quantized,
    "timing": timing,
    "sha256": hashes,
}
receipt_path = run / "verification.json"
if args.check_existing:
    prior = json.loads(receipt_path.read_text())
    assert all(receipt[key] == value for key, value in prior.items()), receipt_path
else:
    with receipt_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
