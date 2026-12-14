"""Strict encoder-body transplant and offline factory regression checks."""
import pytest
import torch
from torchvision.models import resnet18

from src.models import resnet_transfer as transfer
from src.train import build_model, build_optimizer, masked_focal


def synthetic_source(name):
    weights = resnet18(weights=None).state_dict()
    if name == "resnet18_unet_imagenet_body":
        return {k: v for k, v in weights.items() if not k.endswith(".num_batches_tracked")}
    weights["conv1.weight"] = torch.empty(64, 13, 7, 7).normal_()
    return {k: v for k, v in weights.items() if not k.startswith("fc.")}


@pytest.mark.parametrize("name", transfer.BODY_SOURCES)
def test_strict_body_mapping(name):
    torch.manual_seed(7)
    source = synthetic_source(name)
    torch.manual_seed(42)
    model = build_model(dict(model=name), restore=True)
    stem = model.encoder.conv1.weight.detach().clone()
    decoder = model.head.weight.detach().clone()
    mapping = transfer.load_encoder_body(model.encoder, source, model_name=name)
    assert set(mapping["transferred"] + mapping["discarded"]) == source.keys()
    assert len(mapping["transferred"]) == (99 if "imagenet" in name else 119)
    for key in mapping["transferred"]:
        assert torch.equal(model.encoder.state_dict()[key], source[key])
    assert torch.equal(model.encoder.conv1.weight, stem) and torch.equal(model.head.weight, decoder)
    assert len(mapping["retained_fresh_encoder_state"]) == (21 if "imagenet" in name else 1)
    with pytest.raises(ValueError, match="key set"):
        transfer.load_encoder_body(model.encoder, dict(source, unexpected=torch.tensor(0)), model_name=name)
    invalid = dict(source)
    invalid["bn1.weight"] = invalid["bn1.weight"][:1]
    with pytest.raises(ValueError, match="shape or dtype"):
        transfer.load_encoder_body(model.encoder, invalid, model_name=name)
    with pytest.raises(ValueError, match="key set"):
        transfer.load_encoder_body(model.encoder, {k: v for k, v in source.items() if k != "layer4.1.conv2.weight"},
                                   model_name=name)


def test_weights_hash_before_deserialization(tmp_path):
    path = tmp_path / "malformed.pth"
    path.write_bytes(b"test")
    with pytest.raises(ValueError, match="SHA-256"):
        transfer.verified_weights(path, "0" * 64)


def test_factory_masked_updates_and_offline_restore(tmp_path, monkeypatch):
    name = "resnet18_unet_sentinel2_body"
    cfg = dict(model=name, learning_rate=.001, weight_decay=.0001)
    source = synthetic_source(name)
    monkeypatch.setattr(transfer, "verified_weights", lambda *args: source)
    model = build_model(cfg)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 12505249
    assert torch.equal(model.encoder.bn1.weight, source["bn1.weight"])
    x = torch.randn(2, 12, 64, 64)
    optimizer = build_optimizer(model, cfg)
    result = model(x)
    assert result.shape == (2, 1, 64, 64) and torch.isfinite(result).all()
    y = (torch.rand_like(result) > .9).float()
    valid = torch.rand_like(result) > .05
    y[~valid] = float("nan")
    loss = masked_focal(result, y, valid) / valid.sum()
    assert torch.isfinite(loss)
    loss.backward()
    for p in (model.encoder.conv1.weight, model.encoder.layer4[0].conv1.weight, model.head.weight):
        assert torch.isfinite(p.grad).all() and p.grad.count_nonzero()
    optimizer.step()
    saved = tmp_path / "model.pt"
    torch.save(model.state_dict(), saved)
    def forbidden(*args):
        pytest.fail("Restore attempted upstream checkpoint loading")
    monkeypatch.setattr(transfer, "verified_weights", forbidden)
    restored = build_model(cfg, restore=True).eval()
    restored.load_state_dict(torch.load(saved, map_location="cpu", weights_only=True))
    with torch.inference_mode():
        torch.testing.assert_close(restored(x), model.eval()(x), rtol=0, atol=0)
