"""Check ResNet optimizer groups and shared-trainer resume without network."""
import json
from pathlib import Path

import pytest
import torch
import yaml
from torchvision.models import ResNet18_Weights, resnet18

from src import prepare_data, train
from src.fake_data import write_fake


BASE = dict(model="resnet18_unet_pretrained", learning_rate=.001, weight_decay=.0001)
DIFF = dict(BASE, encoder_learning_rate=.0001, decoder_learning_rate=.001)


def test_resnet_parameter_groups():
    model = train.build_model(DIFF, restore=True)
    reference = train.build_optimizer(model, BASE)
    assert len(reference.param_groups) == 1 and reference.param_groups[0]["lr"] == .001
    optimizer = train.build_optimizer(model, DIFF)
    encoder, decoder = optimizer.param_groups
    assert [(g["name"], g["lr"], g["weight_decay"]) for g in optimizer.param_groups] == [
        ("encoder", .0001, .0001), ("decoder", .001, .0001)]
    enc_ids = {id(p) for p in encoder["params"]}
    dec_ids = {id(p) for p in decoder["params"]}
    assert enc_ids == {id(p) for p in model.encoder.parameters()}
    assert dec_ids == {id(p) for part in (model.decoder, model.head) for p in part.parameters()}
    assert enc_ids.isdisjoint(dec_ids)
    assert enc_ids | dec_ids == {id(p) for p in model.parameters() if p.requires_grad}
    with pytest.raises(ValueError, match="two positive finite rates"):
        train.build_optimizer(model, dict(BASE, encoder_learning_rate=.0001))
    with pytest.raises(ValueError, match="unsupported"):
        train.build_optimizer(model, dict(DIFF, model="resnet18_hybrid_unet"))


def test_differential_shared_trainer_offline_resume(tmp_path, monkeypatch):
    write_fake(tmp_path / "raw", tiles=5)
    prepare_data.main(["--raw-dir", str(tmp_path / "raw"), "--out-dir", str(tmp_path),
                       "--notes", str(tmp_path / "notes.md"), "--train-val-only"])
    source = resnet18(weights=None).state_dict()
    calls = []
    def weights(*args, **kwargs):
        calls.append(True)
        return source
    monkeypatch.setattr(ResNet18_Weights, "get_state_dict", weights)
    cfg = yaml.safe_load(Path("configs/phase5j/resnet18_differential.yaml").read_text())
    cfg.update(data_dir=str(tmp_path), run_dir=str(tmp_path / "run"), device="cpu", batch_size=3, epochs=1)
    train.train(cfg)
    train.train(dict(cfg, epochs=2), resume=True)
    assert calls == [True]
    run = Path(cfg["run_dir"])
    history = json.loads((run / "metrics.json").read_text())["history"]
    assert [e["learning_rates"] for e in history] == [{"encoder": .0001, "decoder": .001}] * 2
    state = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    assert all(int(s["step"].item()) == 2 for s in state["optimizer"]["state"].values())
    assert [(g["name"], g["lr"]) for g in state["optimizer"]["param_groups"]] == [
        ("encoder", .0001), ("decoder", .001)]
