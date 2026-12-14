"""Native-resolution hybrid skip and shared-trainer regression tests."""
import pytest
import torch

from src.models.resnet_unet import Stride16Refinement
from src.train import build_model, build_optimizer, masked_focal


CFG = dict(model="resnet18_hybrid_unet", learning_rate=.001, weight_decay=.0001)


def test_hybrid_skip_order_and_position():
    block = Stride16Refinement().eval()
    feature = torch.arange(16.).view(1, 1, 4, 4).expand(1, 256, 4, 4)
    inputs = []
    handle = block.embedding.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    with torch.no_grad():
        output = block(feature)
        torch.testing.assert_close(inputs[0][0, :, 0], torch.arange(16.))
        assert block.position.shape == (1, 16, 64)
        block.position.mul_(0)
        assert not torch.equal(block(feature), output)
    handle.remove()
    with pytest.raises(ValueError, match="4x4"):
        block(feature[:, :, :2, :2])
    with pytest.raises(ValueError, match="native 64x64"):
        build_model(dict(CFG, crop_size=32), restore=True)


@pytest.mark.parametrize("batch", [2, 32])
def test_hybrid_training_and_offline_checkpoint(batch, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("restore attempted upstream weights")
    monkeypatch.setattr("torchvision.models.ResNet18_Weights.get_state_dict", forbidden)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    control = build_model(dict(CFG, model="resnet18_unet_pretrained"), restore=True)
    torch.manual_seed(42)
    hybrid = build_model(CFG, restore=True)
    assert all(torch.equal(v, hybrid.state_dict()[k]) for k, v in control.state_dict().items())
    del control
    hybrid.to(device)
    optimizer = build_optimizer(hybrid, CFG)
    parts = dict(encoder=hybrid.encoder.conv1.weight, decoder=hybrid.head.weight,
                 attention=hybrid.skip_refinement.attention.in_proj_weight,
                 local=hybrid.skip_refinement.local[0].weight, position=hybrid.skip_refinement.position)
    initial = {k: p.detach().clone() for k, p in parts.items()}
    shape = {}
    def observe(name):
        def capture(module, args, out):
            assert torch.isfinite(out).all()
            shape[name] = tuple(out.shape)
        return capture
    handles = [module.register_forward_hook(observe(name)) for name, module in (
        ("layer3", hybrid.encoder.layer3), ("layer4", hybrid.encoder.layer4),
        ("skip", hybrid.skip_refinement), ("local", hybrid.skip_refinement.local))]
    inputs = torch.randn(batch, 12, 64, 64, device=device)
    logits = hybrid(inputs)
    for handle in handles:
        handle.remove()
    assert shape == dict(layer3=(batch, 256, 4, 4), layer4=(batch, 512, 2, 2),
                         skip=(batch, 256, 4, 4), local=(batch, 256, 4, 4))
    assert logits.shape == (batch, 1, 64, 64) and torch.isfinite(logits).all()
    target = (torch.rand_like(logits) < .1).float()
    valid = torch.rand_like(logits) > .05
    target[~valid] = float("nan")
    loss = masked_focal(logits, target, valid) / valid.sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in hybrid.parameters())
    assert torch.stack([torch.isfinite(p.grad).all() for p in hybrid.parameters()]).all()
    assert all(p.grad.count_nonzero() for p in parts.values())
    optimizer.step()
    assert all(not torch.equal(p, initial[k]) and torch.isfinite(p).all() for k, p in parts.items())
    if batch == 2:
        path = tmp_path / "model.pt"
        torch.save(hybrid.state_dict(), path)
        restored = build_model(CFG, restore=True).to(device).eval()
        restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        hybrid.eval()
        with torch.no_grad():
            result = restored(inputs[:1])
            assert result.shape == (1, 1, 64, 64)
            torch.testing.assert_close(result, hybrid(inputs[:1]), rtol=0, atol=0)
