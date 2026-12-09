"""Focused SegFormer transfer and optimizer regression checks."""
import hashlib
import io

import pytest
import torch

from src.models import segformer
from src.train import build_model, build_optimizer, masked_focal


BASE = dict(model="segformer_b0_pretrained", learning_rate=.001, weight_decay=.0001)
DIFF = dict(BASE, encoder_learning_rate=.0001, decoder_learning_rate=.001)


def test_transfer_requires_integrity_and_strict_key_set(tmp_path, monkeypatch):
    torch.manual_seed(42)
    scratch = build_model(dict(BASE, model="segformer_b0_scratch"))
    enc = scratch.model.segformer.state_dict()
    src = {"segformer." + k: v for k, v in enc.items()}
    stem = "segformer." + segformer.MIT_B0_STEM
    src[stem] = torch.randn(32, 3, 7, 7)
    src.update({"classifier.weight": torch.zeros(1000, 256), "classifier.bias": torch.zeros(1000)})
    path = tmp_path / "synthetic.bin"
    torch.save(src, path)
    with pytest.raises(ValueError, match="SHA-256"):
        segformer.load_imagenet_encoder(scratch.model.segformer, path)
    monkeypatch.setattr(segformer, "MIT_B0_CACHE", path)
    monkeypatch.setattr(segformer, "MIT_B0_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    torch.manual_seed(42)
    transferred = build_model(BASE)
    for key, value in transferred.model.decode_head.state_dict().items():
        torch.testing.assert_close(value, scratch.model.decode_head.state_dict()[key], rtol=0, atol=0)
    weights = transferred.model.segformer.state_dict()[segformer.MIT_B0_STEM]
    torch.testing.assert_close(weights, src[stem].sum(1, keepdim=True).expand_as(weights) / 12)
    src["unexpected"] = torch.tensor(0)
    torch.save(src, path)
    monkeypatch.setattr(segformer, "MIT_B0_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="Unexpected tensors"):
        segformer.load_imagenet_encoder(transferred.model.segformer, path)


def test_differential_optimizer_update_and_offline_round_trip(monkeypatch):
    def fail(*args):
        pytest.fail("checkpoint restoration attempted upstream loading")
    monkeypatch.setattr(segformer, "load_imagenet_encoder", fail)
    model = build_model(DIFF, restore=True)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 3_728_513
    shared = build_optimizer(model, BASE)
    assert len(shared.param_groups) == 1 and shared.param_groups[0]["lr"] == .001
    optimizer = build_optimizer(model, DIFF)
    groups = optimizer.param_groups
    assert [(g["name"], g["lr"], g["weight_decay"]) for g in groups] == [
        ("encoder", .0001, .0001), ("decoder", .001, .0001)]
    partition = [id(p) for g in groups for p in g["params"]]
    assert len(partition) == len(set(partition)) == len(list(model.parameters()))
    assert set(partition) == {id(p) for p in model.parameters()}
    assert {id(p) for p in groups[0]["params"]} == {id(p) for p in model.model.segformer.parameters()}
    assert {id(p) for p in groups[1]["params"]} == {id(p) for p in model.model.decode_head.parameters()}
    x = torch.randn(2, 12, 64, 64)
    logits = model(x)
    assert logits.shape == (2, 1, 64, 64) and torch.isfinite(logits).all()
    labels = (torch.rand_like(logits) > .9).float()
    valid = torch.rand_like(logits) > .05
    labels[~valid] = float("nan")
    loss = masked_focal(logits, labels, valid) / valid.sum()
    assert torch.isfinite(loss)
    loss.backward()
    tracked = [g["params"][0] for g in groups]
    initial = [p.detach().clone() for p in tracked]
    assert all(torch.isfinite(p.grad).all() and p.grad.count_nonzero() for p in tracked)
    optimizer.step()
    assert all(torch.isfinite(p).all() and not torch.equal(p, before) for p, before in zip(tracked, initial))
    buffer = io.BytesIO()
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), buffer)
    buffer.seek(0)
    state = torch.load(buffer, weights_only=True)
    restored = build_model(DIFF, restore=True)
    opt = build_optimizer(restored, DIFF)
    restored.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    assert [(g["name"], g["lr"]) for g in opt.param_groups] == [("encoder", .0001), ("decoder", .001)]
    model.eval()
    restored.eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)
