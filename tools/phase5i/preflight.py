"""Verify official encoder initialization and perform bounded non-scoring smoke checks."""
import json
import shutil
import sys
import time
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import SequentialSampler

from src.constants import INPUT_CHANNELS, TARGET
from src.data import load_split
from src.experiment import host_peak_mib
from src.models.resnet_transfer import SENTINEL_REVISION, checkpoint_spec, load_encoder_body, verified_weights
from src.tfrecord_io import _fields, iter_records
from src.train import build_model, build_optimizer, make_loaders, masked_focal, save_checkpoint, train_epoch
from tools.phase4.preflight import digest
from tools.phase5d.analyze import ARTIFACTS
from tools.phase5d.preflight import DATASET, order, read_json, sha256
from tools.phase5f.preflight import config, write_json
from tools.phase5g.preflight import registry
from tools.phase5h.preflight import archives

ROOT = Path("runs/phase5i")
OUTPUT = Path("results/phase5i")
CONFIGS = [Path(f"configs/phase5i/{arm}.yaml") for arm in ("t1", "t2")]


def verify_archive():
    records = archives()
    prior = [r for r in registry() if r.get("study") == "phase5h_hybrid"]
    assert len(prior) == 1 and prior[0]["status"] == "completed"
    row = prior[0]
    run = Path(row["artifacts"]["best.pt"]).parent
    receipt = read_json(Path("results/phase5h") / f"{run.name}_verification.json")
    assert row == read_json(run / "provenance.json") and row["dataset_fingerprint"] == DATASET
    assert receipt["verified"] and receipt["run_id"] == row["run_id"] and set(receipt["sha256"]) == set(ARTIFACTS)
    for name, value in receipt["sha256"].items():
        assert sha256(run / name) == value, (run, name)
    records[run.name] = receipt["sha256"]
    assert len(records) == 24
    return records


def feature_names(meta):
    """Read only serialized field names from the listed train and validation shards."""
    report = {}
    for split, shard_type in (("train", "train"), ("val", "eval")):
        split_meta = meta["splits"][split]
        names = Counter()
        count = 0
        for filename in split_meta["files"]:
            assert filename.startswith(f"next_day_wildfire_spread_{shard_type}_")
            assert Path(filename).name == filename
            for record in iter_records(Path("data/raw", filename)):
                keys = {
                    name.decode("utf-8")
                    for field, wire, features in _fields(record) if (field, wire) == (1, 2)
                    for field, wire, entry in _fields(features) if (field, wire) == (1, 2)
                    for field, wire, name in _fields(entry) if (field, wire) == (1, 2)
                }
                names.update(keys)
                count += 1
        assert count == split_meta["n"]
        report[split] = dict(records=count, shards=len(split_meta["files"]), feature_occurrences=dict(names),
                             fields_outside_model_inputs_and_target=sorted(names.keys() - set(INPUT_CHANNELS + [TARGET])))
    return report


def preflight():
    prior = read_json(Path("results/phase4_seed42_initialization.json"))
    assert (sys.version.split()[0], str(torch.__version__), torchvision.__version__, torch.version.cuda) == (
        "3.13.14", "2.11.0+cu128", "0.26.0+cu128", "12.8")
    assert torch.cuda.get_device_name() == prior["gpu"] and torch.backends.cudnn.version() == prior["cudnn"]
    assert torch.backends.cudnn.allow_tf32 == prior["cudnn_allow_tf32"]
    assert torch.get_float32_matmul_precision() == prior["matmul_precision"]
    archive = verify_archive()
    configs = [config(path) for path in CONFIGS]
    base = config(Path("runs/phase4_resnet18_unet_pretrained_focal_fp32_seed42/config.yaml"))
    for cfg in configs:
        run = Path(cfg["run_dir"])
        assert cfg == dict(base, model=cfg["model"], run_dir=run.as_posix(), epochs=15,
                           early_stopping=False, improvement_study="phase5i_encoder_body")
        assert not run.exists() and not any(r["run_id"] == run.name for r in registry())
    data = Path(base["data_dir"])
    meta = read_json(data / "meta.json")
    assert meta["dataset_fingerprint_sha256"] == DATASET and set(meta["splits"]) == {"train", "val"}
    assert meta["subset"] is None and not any(meta["overlap"].values())
    for path, item in read_json(Path("results/phase5a_handoff_receipt.json"))[
            "manifest"]["validation_reconstruction_hashes"].items():
        assert sha256(Path(path)) == item["sha256"], path
    field_report = feature_names(meta)
    print(f"Verified 24 archived artifact sets and inspected train/validation TFRecord names: {field_report}.", flush=True)

    torch.manual_seed(42)
    fresh = build_model(dict(base, model="resnet18_unet_scratch"))
    assert digest(fresh.state_dict()) == prior["initialization"]["resnet18_unet_scratch"]["state_sha256"]
    fresh_state = fresh.state_dict()
    arms = []
    for cfg, path in zip(configs, CONFIGS, strict=True):
        name = cfg["model"]
        source_path, checksum = checkpoint_spec(name)
        source = verified_weights(source_path, checksum)
        torch.manual_seed(42)
        model = build_model(cfg)
        state = model.state_dict()
        torch.manual_seed(42)
        audit_model = build_model(cfg, restore=True)
        mapping = load_encoder_body(audit_model.encoder, source, model_name=name)
        assert digest(audit_model.state_dict()) == digest(state)
        for key in mapping["transferred"]:
            assert torch.equal(state[f"encoder.{key}"], source[key]), key
        for key in mapping["retained_fresh_encoder_state"]:
            assert torch.equal(state[f"encoder.{key}"], fresh_state[f"encoder.{key}"]), key
        decoder = {k: v for k, v in state.items() if k.startswith(("decoder.", "head."))}
        assert all(torch.equal(v, fresh_state[k]) for k, v in decoder.items())
        total = sum(p.numel() for p in model.parameters())
        assert total == sum(p.numel() for p in model.parameters() if p.requires_grad) == 12505249
        arms.append(dict(model=name, config_sha256=sha256(path), source_path=source_path.name,
                         source_bytes=source_path.stat().st_size, source_sha256=checksum,
                         source_tensors=len(source), source_stem_shape=list(source["conv1.weight"].shape),
                         source_bn1_batches_tracked=int(source["bn1.num_batches_tracked"]) if
                         "bn1.num_batches_tracked" in source else None,
                         source_bn_counter_range=(
                             [min(counters), max(counters)] if (counters := [
                                 int(v) for k, v in source.items() if k.endswith(".num_batches_tracked")]) else None),
                         stem_sha256=digest({"conv1": model.encoder.conv1.weight.detach()}),
                         decoder_sha256=digest(decoder), fresh_decoder_tensors=sorted(decoder),
                         state_sha256=digest(state), body_sha256=digest({
                             k: v for k, v in state.items() if k.startswith("encoder.") and k != "encoder.conv1.weight"}),
                         body_trainable_sha256=digest({
                             k: p.detach() for k, p in model.named_parameters()
                             if k.startswith("encoder.") and k != "encoder.conv1.weight"}),
                         parameters=total, mapping=mapping))
    assert arms[0]["stem_sha256"] == arms[1]["stem_sha256"]
    assert arms[0]["decoder_sha256"] == arms[1]["decoder_sha256"]
    assert arms[0]["body_sha256"] != arms[1]["body_sha256"]
    assert arms[0]["body_trainable_sha256"] != arms[1]["body_trainable_sha256"]
    expected_order = [order(configs[0], epoch) for epoch in range(1, 16)]
    assert expected_order == [order(configs[1], epoch) for epoch in range(1, 16)]
    preflight_data = dict(
        fingerprint=DATASET, prior_run_hashes=archive, checkpoint_revision=SENTINEL_REVISION,
        ndws_serialized_feature_names=field_report, arms=arms, expected_train_order=expected_order,
        environment=dict(python=sys.version.split()[0], torch=str(torch.__version__),
                         torchvision=torchvision.__version__, cuda=torch.version.cuda, gpu=prior["gpu"],
                         cudnn=prior["cudnn"], cudnn_allow_tf32=prior["cudnn_allow_tf32"],
                         matmul_precision=prior["matmul_precision"],
                         disk_free_gib=shutil.disk_usage(".").free / 2**30,
                         gpu_free_gib=torch.cuda.mem_get_info()[0] / 2**30))
    return configs, preflight_data


def smoke(cfg, tag, *, root=ROOT):
    run = root / f"smoke_{tag}"
    run.mkdir(parents=True)
    device = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats(device)
    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    tracked = (model.encoder.conv1.weight, model.encoder.layer4[0].conv1.weight, model.head.weight)
    initial = [p.detach().clone() for p in tracked]
    counts = {"optimizer_steps": 0, "samples_seen": 0}
    loaders = make_loaders(cfg, list(range(len(INPUT_CHANNELS))), device, 1)

    def batches():
        for x, y, valid in islice(loaders["train"], 4):
            assert x.shape == (32, 12, 64, 64) and x.dtype == torch.float32 and torch.isfinite(x).all()
            assert y.shape == valid.shape == (32, 1, 64, 64) and valid.dtype == torch.bool
            assert ((y == 0) | ((y == 1) & valid)).all()
            yield x, y, valid

    def check_step(logits, loss, module):
        assert logits.shape == (32, 1, 64, 64) and logits.dtype == torch.float32
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None for g in grads)
        assert torch.stack([torch.isfinite(g).all() for g in grads]).all()
        assert torch.stack([(p.grad != 0).any() for p in tracked]).all()

    start = time.perf_counter()
    loss = train_epoch(model, batches(), optimizer, device, False, masked_focal, counts=counts, check_step=check_step)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    assert counts["optimizer_steps"] == 4 and np.isfinite(loss)
    assert all(torch.isfinite(p).all() and not torch.equal(p, before) for p, before in zip(tracked, initial, strict=True))
    path = run / "smoke.pt"
    save_checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    restored = build_model(cfg, restore=True).to(device).eval()
    restored.load_state_dict(state["model"], strict=True)
    restored_optimizer = build_optimizer(restored, cfg)
    restored_optimizer.load_state_dict(state["optimizer"])
    assert all(int(s["step"].item()) == 4 for s in restored_optimizer.state.values())
    def optimizer_settings(instance):
        return [{"name": group.get("name", "shared"), "lr": group["lr"],
                 "weight_decay": group["weight_decay"]} for group in instance.param_groups]
    groups = optimizer_settings(optimizer)
    assert groups == optimizer_settings(restored_optimizer)
    loader = loaders["val"]
    assert isinstance(loader.sampler, SequentialSampler) and not loader.drop_last
    x, y, valid = next(iter(loader))
    _, raw_labels = load_split("val", cfg["data_dir"])
    np.testing.assert_array_equal(y[:, 0].numpy(), raw_labels[:32] == 1)
    np.testing.assert_array_equal(valid[:, 0].numpy(), raw_labels[:32] != -1)
    with torch.inference_mode():
        prediction = restored(x.to(device))
        assert torch.isfinite(prediction).all()
        torch.testing.assert_close(prediction, model.eval()(x.to(device)), rtol=0, atol=0)
    return dict(arm=tag, **counts, validation_order_verified_on_first_batch=True, validation_scores_computed=False,
                finite_logits_loss_gradients=True, stem_body_decoder_updated=True, checkpoint_restored=True,
                optimizer_groups=groups, train_loss=loss,
                training_loop_seconds=duration, tiles_per_second_with_gradient_checks=counts["samples_seen"] / duration,
                gpu_allocated_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                gpu_reserved_peak_mib=torch.cuda.max_memory_reserved() / 2**20,
                host_working_set_peak_mib=host_peak_mib())


def main():
    configs, evidence = preflight()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "compatibility.json", evidence)
    reports = [smoke(cfg, tag) for cfg, tag in zip(configs, ("t1", "t2"), strict=True)]
    write_json(OUTPUT / "smoke.json", reports)
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == "__main__":
    main()
