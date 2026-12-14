"""Verify the Phase 5G replication inputs and write its pre-training record."""
import json
import shutil
import sys
from pathlib import Path

import torch
import torchvision

from src.models.segformer import MIT_B0_CACHE, MIT_B0_REVISION, MIT_B0_SHA256
from src.train import build_model
from tools.phase4.preflight import digest
from tools.phase5d.analyze import ARTIFACTS
from tools.phase5d.preflight import DATASET, order, read_json, sha256
from tools.phase5f.preflight import ROOT as PHASE5F, config, write_json

ROOT = Path("runs/phase5g")
STUDY = "phase5g_segformer_replication"
SEEDS = (42, 43, 44)
CONFIGS = {seed: Path(f"configs/phase5g/a1_seed{seed}.yaml") for seed in SEEDS[1:]}


def scratch_run(seed):
    return Path(f"runs/phase4_segformer_focal_fp32_seed{seed}")


def registry():
    return [json.loads(line) for line in Path("runs/experiment_registry.jsonl").read_text().splitlines()]


def verify_archives(entries):
    runs = [row for row in entries if row["status"] == "completed" and (
        row["kind"] == "official" or row.get("study") in ("phase5d_loss_screen", "phase5f_pretrained_segformer"))]
    assert sum(row["kind"] == "official" for row in runs) == 15
    assert sum(row.get("study") == "phase5d_loss_screen" for row in runs) == 4
    assert sum(row.get("study") == "phase5f_pretrained_segformer" for row in runs) == 2
    assert len(runs) == len({row["run_id"] for row in runs}) == 21
    verified = []
    for item in runs:
        run = Path(item["artifacts"]["best.pt"]).parent
        if item["kind"] == "official":
            path = run / "verification.json"
        else:
            phase = "phase5d" if item["study"] == "phase5d_loss_screen" else "phase5f"
            path = Path("results", phase, f"{run.name}_verification.json")
        receipt = read_json(path)
        assert receipt["verified"] and receipt["run_id"] == item["run_id"]
        assert item["dataset_fingerprint"] == DATASET and read_json(run / "provenance.json") == item
        assert set(receipt["sha256"]) == set(ARTIFACTS)
        for name, expected in receipt["sha256"].items():
            assert sha256(run / name) == expected, (run, name)
        verified.append(dict(run_id=item["run_id"], receipt=path.as_posix(), sha256=receipt["sha256"]))
    return verified


def main():
    phase4 = read_json(Path("results/phase4_multiseed_initialization.json"))
    phase5f = read_json(PHASE5F / "preflight.json")
    env = phase4["environment"]
    assert (sys.version.split()[0], str(torch.__version__), torchvision.__version__, torch.version.cuda) == (
        phase4["python"], env["torch"], env["torchvision"], env["cuda"])
    assert torch.cuda.is_available() and torch.cuda.get_device_name() == env["gpu"]
    assert torch.backends.cudnn.version() == env["cudnn"]
    assert torch.backends.cudnn.allow_tf32 == env["cudnn_allow_tf32"]
    assert torch.get_float32_matmul_precision() == env["matmul_precision"]
    assert sha256(MIT_B0_CACHE) == MIT_B0_SHA256 == phase5f["checkpoint_sha256"]
    assert MIT_B0_REVISION == phase5f["source_revision"]
    reference = config(Path("configs/phase5f/a1.yaml"))
    assert config(Path(reference["run_dir"], "config.yaml")) == reference
    data = Path(reference["data_dir"])
    meta = read_json(data / "meta.json")
    assert {k: v["n"] for k, v in meta["splits"].items()} == {"train": 14979, "val": 1877}
    assert meta["subset"] is None and not any(meta["overlap"].values())
    assert meta["dataset_fingerprint_sha256"] == DATASET == phase4["dataset_fingerprint"]
    manifest = read_json(Path("results/phase5a_handoff_receipt.json"))["manifest"]
    for path, item in manifest["validation_reconstruction_hashes"].items():
        assert sha256(Path(path)) == item["sha256"], path
    entries = registry()
    verified = verify_archives(entries)
    print("All 21 archived run receipts and artifact hashes verified.", flush=True)
    recorded_initial = {r["seed"]: r["state_sha256"] for r in phase4["runs"] if r["model"] == "B"}
    recorded_initial[42] = phase5f["scratch_state_sha256"]
    new_rows = {}
    for seed in SEEDS:
        original = scratch_run(seed)
        scratch = config(original / "config.yaml")
        path = CONFIGS.get(seed, Path("configs/phase5f/a1.yaml"))
        cfg = config(path)
        arm = Path(cfg["run_dir"])
        changes = {"model", "run_dir", "improvement_study", "early_stopping"}
        assert {k: v for k, v in cfg.items() if k not in changes} == {
            k: v for k, v in scratch.items() if k not in changes}
        assert cfg == dict(reference, seed=seed, run_dir=arm.as_posix(),
                           improvement_study=STUDY if seed != 42 else reference["improvement_study"])
        if seed != 42:
            assert not arm.exists() and not any(r["run_id"] == arm.name for r in entries), arm
        torch.manual_seed(seed)
        scratch_model = build_model(scratch)
        scratch_state = digest(scratch_model.state_dict())
        assert scratch_state == recorded_initial[seed]
        decoder = digest(scratch_model.model.decode_head.state_dict())
        torch.manual_seed(seed)
        pretrained = build_model(cfg)
        state = digest(pretrained.state_dict())
        assert digest(pretrained.model.decode_head.state_dict()) == decoder
        encoder = digest(pretrained.model.segformer.state_dict())
        assert encoder == phase5f["arms"][0]["encoder_sha256"]
        assert sum(p.numel() for p in pretrained.parameters() if p.requires_grad) == 3728513
        orders = [order(scratch, epoch) for epoch in range(1, 31)]
        if seed == 42:
            assert state == phase5f["arms"][0]["state_sha256"]
            assert orders == phase5f["expected_train_order"]
        else:
            observed = [json.loads(line)["train_order_sha256"] for line in
                        (original / "epoch_telemetry.jsonl").read_text().splitlines()]
            assert observed == orders == phase4["expected_train_order"][str(seed)][:30]
        new_rows[str(seed)] = dict(scratch_run_id=original.name, pretrained_run_id=arm.name,
                                   config_source_sha256=sha256(path), scratch_state_sha256=scratch_state,
                                   pretrained_state_sha256=state, encoder_sha256=encoder,
                                   matching_decoder_sha256=decoder, expected_train_order=orders)
    assert len({r["matching_decoder_sha256"] for r in new_rows.values()}) == 3
    for first, second in ((42, 43), (43, 44)):
        assert new_rows[str(first)]["expected_train_order"][1:] == new_rows[str(second)]["expected_train_order"][:-1]
    ROOT.mkdir(exist_ok=True)
    write_json(ROOT / "preflight.json", dict(
        dataset_fingerprint=DATASET, checkpoint_sha256=MIT_B0_SHA256, checkpoint_revision=MIT_B0_REVISION,
        archived_runs=verified, seeds=new_rows, execution_order=[43, 44],
        environment=dict(env, python=sys.version.split()[0], disk_free_gib=shutil.disk_usage(".").free / 2**30,
                         gpu_free_gib=torch.cuda.mem_get_info()[0] / 2**30)))
    print("Initialization, paired decoders, and 90 expected sampler hashes verified.", flush=True)


if __name__ == "__main__":
    main()
