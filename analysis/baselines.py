"""Reproduce Səbuhi's baseline scores in FP32 without rewriting runs or results."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src import baselines as base
from src.data import load_split, load_stats
from .inputs import ROOT, digest, load_validation


def export(data, out):
    previous, _, manifest = load_validation(data)
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    if (meta.get("dataset_fingerprint_sha256") != manifest["dataset_fingerprint"]
            or meta.get("subset") is not None or meta["overlap"]["train-val"] != 0):
        raise ValueError("Expected the full Phase 6A --train-val-only conversion.")
    # The original converter wrote Windows newlines. Allow the equivalent LF file.
    stats_bytes = (data / "stats.json").read_text(encoding="utf-8").replace("\n", "\r\n").encode()
    expected = manifest["validation_reconstruction_hashes"]["data/processed/stats.json"]["sha256"]
    if hashlib.sha256(stats_bytes).hexdigest() != expected:
        raise ValueError("Train normalization statistics differ from the Phase 6A manifest")
    cfg_path = ROOT / "configs/baselines.yaml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    lr = config["logreg"]
    stats = load_stats(data)
    x, y = load_split("train", data)
    val_x, _ = load_split("val", data)
    receipt = {"dataset_fingerprint": manifest["dataset_fingerprint"],
               "config_sha256": digest(cfg_path), "numpy": np.__version__,
               "torch": torch.__version__, "device": "cpu", "threads": torch.get_num_threads(),
               "seed": config["seed"], "prediction_sha256": {}, "weights_sha256": {}}

    def save(name, scores):
        path = out / name / "val_pred.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, scores.astype(np.float32, copy=False), allow_pickle=False)
        receipt["prediction_sha256"][name] = digest(path)
        print(f"{name}: exported {len(scores)} validation tiles", flush=True)

    save("persistence", (previous == 1).astype(np.float32))
    for name, neighborhood in (("logreg", 0), ("logreg_nbr", lr["neighborhood"])):
        base.set_seed(config["seed"])
        features, labels = base.collect_train_pixels(
            x, y, stats, neighborhood, lr["max_pixels"], np.random.default_rng(config["seed"]), "cpu")
        model, _ = base.fit_logreg(features, labels, lr, "cpu")
        del features, labels
        save(name, base.logreg_prob(model, val_x, stats, neighborhood, "cpu"))
        checkpoint = out / name / "best.pt"
        torch.save(model.state_dict(), checkpoint)
        receipt["weights_sha256"][name] = digest(checkpoint)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    export(args.data, Path("handoff/baselines"))
