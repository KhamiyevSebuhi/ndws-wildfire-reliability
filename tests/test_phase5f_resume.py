"""Exercise the shared trainer's differential checkpoint resume without upstream weights."""
import json
from pathlib import Path

import torch
import yaml

from src import prepare_data, train
from src.fake_data import write_fake
from src.models import segformer


def test_shared_trainer_resumes_segformer_with_differential_lr(tmp_path, monkeypatch):
    write_fake(tmp_path / "raw", tiles=5)
    prepare_data.main(["--raw-dir", str(tmp_path / "raw"), "--out-dir", str(tmp_path),
                       "--notes", str(tmp_path / "notes.md"), "--train-val-only"])
    cfg = yaml.safe_load(Path("configs/phase5f/a2.yaml").read_text())
    cfg.update(data_dir=str(tmp_path), run_dir=str(tmp_path / "run"), device="cpu",
               batch_size=3, epochs=1)
    loads = []
    monkeypatch.setattr(segformer, "load_imagenet_encoder", lambda *args: loads.append(True))
    train.train(cfg)
    train.train(dict(cfg, epochs=2), resume=True)
    assert loads == [True]
    run = Path(cfg["run_dir"])
    history = json.loads((run / "metrics.json").read_text())["history"]
    assert [e["learning_rates"] for e in history] == [{"encoder": .0001, "decoder": .001}] * 2
    checkpoint = torch.load(run / "last.pt", weights_only=True)
    groups = checkpoint["optimizer"]["param_groups"]
    assert [(g["name"], g["lr"]) for g in groups] == [("encoder", .0001), ("decoder", .001)]
    assert all(int(s["step"].item()) == 2 for s in checkpoint["optimizer"]["state"].values())
