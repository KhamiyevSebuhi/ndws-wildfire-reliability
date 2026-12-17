import pytest
import torch

from src.models.temporal_residual import TemporalResidualUNet
from src.models.unet import UNET


@pytest.mark.parametrize("mode", ["gru", "mean", "concat"])
def test_temporal_residual(mode):
    torch.manual_seed(42)
    base = UNET(in_channels=10, features=(16,32,64)).eval()
    torch.manual_seed(42)
    net = TemporalResidualUNet(mode).eval()
    x = torch.rand(2,10,32,32)
    with torch.no_grad():
        torch.testing.assert_close(net(x),base(x))
        encoded = net.temporal(x)
        changed = x.clone()
        changed[:,[1,6,7,8,9]] = 0
        torch.testing.assert_close(encoded,net.temporal(changed))
        reversed_days = net.temporal(x, reverse=True)
        if mode == "mean":
            torch.testing.assert_close(encoded,reversed_days)
        else:
            assert not torch.allclose(encoded,reversed_days)
        net.project.weight.fill_(0.01)
    net(x).square().mean().backward()
    for module in (net.daily,net.mix,net.project):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
        assert any(p.grad.abs().sum()>0 for p in module.parameters())
