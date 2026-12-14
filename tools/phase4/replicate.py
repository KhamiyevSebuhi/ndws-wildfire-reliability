"""Generate the registered seed-43/44 queue and run it sequentially."""
import argparse
import ctypes
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import yaml

from .compare import MODELS
from .preflight import digest


ORDER = (("A", 43), ("B", 44), ("B", 43), ("A", 44), ("C", 43),
         ("D", 44), ("E", 43), ("C", 44), ("D", 43), ("E", 44))
DIR = Path(".venv-gpu/phase4c-inputs")
SEED42 = Path("results/phase4_seed42_initialization.json")
ARCH = {letter: key for letter, _, key in MODELS}
OUTPUT = Path("results/phase4_multiseed_initialization.json")


def setup_env():
    return dict(os.environ, TORCH_HOME=str(Path(".torch-cache").resolve()),
                PYTHONPATH=str(Path("tools/phase4").resolve()),
                OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", HF_HUB_OFFLINE="1")


def prepare():
    import torch
    import torchvision
    from src.constants import N_CHANNELS
    from src.train import build_model, make_loaders

    source = json.loads(SEED42.read_text())
    fingerprint = source["dataset_fingerprint"]
    meta = json.loads(Path("data/processed/meta.json").read_text())
    assert meta["dataset_fingerprint_sha256"] == fingerprint
    assert {k: v["n"] for k, v in meta["splits"].items()} == {"train": 14979, "val": 1877}
    assert all(Path("data/processed", f"{s}_{k}.npy").is_file()
               for s in ("train", "val") for k in ("x", "y"))
    assert torch.cuda.is_available() and torch.cuda.get_device_name() == source["gpu"]
    assert (sys.version.split()[0], str(torch.__version__), torchvision.__version__, torch.version.cuda) == (
        "3.13.14", source["torch"], source["torchvision"], source["cuda"])
    assert torch.backends.cudnn.version() == source["cudnn"]
    assert torch.backends.cudnn.allow_tf32 == source["cudnn_allow_tf32"]
    assert torch.get_float32_matmul_precision() == source["matmul_precision"]
    with Path(".torch-cache/hub/checkpoints/resnet18-f37072fd.pth").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == source["pretrained_sha256"]

    registry = [json.loads(s) for s in Path("runs/experiment_registry.jsonl").read_text().splitlines()]
    for info in source["initialization"].values():
        run = Path("runs", info["run"])
        provenance = json.loads((run / "provenance.json").read_text())
        assert [r for r in registry if r["run_id"] == run.name] == [provenance]
        assert provenance["dataset_fingerprint"] == fingerprint
        receipt = json.loads((run / "verification.json").read_text())
        assert receipt["verified"]
        for name, sha in receipt["sha256"].items():
            with (run / name).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == sha, (run, name)

    def sample_order(cfg, epoch):
        loader = make_loaders(cfg, list(range(N_CHANNELS)), torch.device("cpu"), epoch)["train"]
        assert loader.sampler.generator is loader.generator
        iterator = iter(loader)
        hashes = hashlib.sha256()
        count = 0
        # This is the actual iterator's index stream, including its private
        # generator's loader-seed draw, without loading or normalizing tiles.
        for batch in iterator._sampler_iter:
            for index in batch:
                hashes.update(struct.pack("<q", index))
                count += 1
        assert count == 14976
        return hashes.hexdigest()

    memory = (ctypes.c_uint64 * 8)()
    memory[0] = 64
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    info = {
        "dataset_fingerprint": fingerprint, "pretrained_sha256": source["pretrained_sha256"],
        "environment": {key: source[key] for key in (
            "torch", "torchvision", "cuda", "cudnn", "gpu", "cudnn_allow_tf32", "matmul_precision")},
        "python": sys.version.split()[0], "available_ram_gib": memory[2] / 2**30,
        "disk_free_gib": shutil.disk_usage(".").free / 2**30,
        "runs": [], "expected_train_order": {},
    }
    DIR.mkdir(exist_ok=True)
    for position, (letter, seed) in enumerate(ORDER, 1):
        key = ARCH[letter]
        baseline = Path("runs", source["initialization"][key]["run"], "config.yaml")
        cfg = yaml.safe_load(baseline.read_text())
        assert cfg["seed"] == 42 and cfg["loss"] == "focal" and cfg["amp"] is False
        cfg["seed"] = seed
        cfg["run_dir"] = cfg["run_dir"].removesuffix("42") + str(seed)
        run = Path(cfg["run_dir"])
        matching = [r for r in registry if r["run_id"] == run.name]
        assert len(matching) <= 1 and (not matching or matching[0]["status"] == "completed")
        assert matching or not run.exists() or not any(run.iterdir()), run
        path = DIR / f"{letter}{seed}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        torch.manual_seed(seed)
        model = build_model(cfg)
        state = model.state_dict()
        encoder = {k: v for k, v in state.items() if k.startswith("encoder.")}
        decoder = {k: v for k, v in state.items() if k.startswith(("decoder.", "head."))}
        row = dict(position=position, model=letter, seed=seed, architecture=cfg["model"],
                   run_dir=run.as_posix(), config=path.as_posix(), state_sha256=digest(state),
                   parameters=sum(p.numel() for p in model.parameters()),
                   trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   encoder_sha256=digest(encoder) if encoder else None,
                   decoder_sha256=digest(decoder) if decoder else None,
                   shapes_sha256=hashlib.sha256(json.dumps(
                       {k: list(v.shape) for k, v in state.items()}, sort_keys=True).encode()).hexdigest())
        if letter == "E":
            frozen = {name for name, p in model.named_parameters() if not p.requires_grad}
            assert frozen == {name for name, _ in model.named_parameters()
                              if name.startswith(("encoder.layer1.", "encoder.layer2."))}
            model.train()
            assert model.encoder.conv1.weight.requires_grad
            assert not model.encoder.layer1.training and not model.encoder.layer2.training
            row["frozen_state_sha256"] = digest({k: v for k, v in state.items()
                                              if k.startswith(("encoder.layer1.", "encoder.layer2."))})
        assert row["parameters"] == source["initialization"][key]["parameters"]
        assert row["trainable"] == source["initialization"][key]["trainable"]
        assert row["state_sha256"] != source["initialization"][key]["state_sha256"]
        orders = info["expected_train_order"]
        if str(seed) not in orders:
            orders[str(seed)] = [sample_order(cfg, epoch) for epoch in range(1, 31)]
        torch.rand(97)
        assert sample_order(cfg, 1) == orders[str(seed)][0]
        info["runs"].append(row)

    by_seed = {(r["model"], r["seed"]): r for r in info["runs"]}
    for seed in (43, 44):
        c, d, e = [by_seed[k, seed] for k in "CDE"]
        assert c["shapes_sha256"] == d["shapes_sha256"] == e["shapes_sha256"]
        assert c["decoder_sha256"] == d["decoder_sha256"] == e["decoder_sha256"]
        assert c["encoder_sha256"] != d["encoder_sha256"] and d["state_sha256"] == e["state_sha256"]
        assert d["encoder_sha256"] == source["initialization"]["resnet18_unet_pretrained"]["encoder_sha256"]
    for letter in ARCH:
        assert by_seed[letter, 43]["state_sha256"] != by_seed[letter, 44]["state_sha256"]
    assert info["expected_train_order"]["43"] != info["expected_train_order"]["44"]
    OUTPUT.write_bytes((json.dumps(info, indent=2) + "\n").encode())
    print(f"Preflight verified 10 configurations and 60 sampler orders. RAM {info['available_ram_gib']:.2f} GiB, disk {info['disk_free_gib']:.2f} GiB.")


def execute():
    info = json.loads(OUTPUT.read_text())
    assert [(r["model"], r["seed"]) for r in info["runs"]] == list(ORDER)
    env = setup_env()
    failures = []
    for row in info["runs"]:
        run = Path(row["run_dir"])
        tag = f"{row['model']}{row['seed']}"
        print(f"START {tag}", flush=True)
        registry = [json.loads(s) for s in Path("runs/experiment_registry.jsonl").read_text().splitlines()]
        matches = [entry for entry in registry if entry["run_id"] == run.name]
        assert len(matches) <= 1
        if not matches:
            if run.exists() and any(run.iterdir()):
                print(f"PRESERVED_PARTIAL {tag}", flush=True)
                failures.append(tag)
                continue
            with Path(f"results/phase4c_{tag}_log.txt").open("x", encoding="utf-8") as log:
                process = subprocess.Popen(
                    [sys.executable, "-u", "-m", "src.train", "--config", row["config"], "--record-experiment"],
                    env=dict(env, NDWS_OFFICIAL_TELEMETRY="1", PYTHONIOENCODING="utf-8"),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                )
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    if not line.startswith("Epoch telemetry "):
                        print(line.rstrip(), flush=True)
                if process.wait():
                    failures.append(tag)
                    print(f"TRAIN_FAILED {tag}", flush=True)
                    continue
        verify = [sys.executable, "-m", "tools.phase4.verify_run", run.as_posix(), row["config"]]
        if (run / "verification.json").exists():
            verify.append("--check-existing")
        result = subprocess.run(verify, env=dict(env, NDWS_OFFICIAL_TELEMETRY="0"),
                                text=True, capture_output=True)
        if result.returncode:
            print(result.stdout + result.stderr, flush=True)
            failures.append(tag)
            continue
        telemetry = [json.loads(line) for line in (run / "epoch_telemetry.jsonl").read_text().splitlines()]
        expected = info["expected_train_order"][str(row["seed"])]
        if not all(e["train_order_samples"] == 14976 and
                   e["train_order_sha256"] == expected[e["epoch"] - 1] for e in telemetry):
            print(f"SAMPLER_MISMATCH {tag}", flush=True)
            failures.append(tag)
            continue
        print(f"VERIFIED {tag} ({len(telemetry)} epochs and matching sampler fingerprints)", flush=True)
    return bool(failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "execute"))
    args = parser.parse_args()
    if args.action == "prepare":
        os.environ.update(setup_env())
        prepare()
    else:
        sys.exit(execute())
