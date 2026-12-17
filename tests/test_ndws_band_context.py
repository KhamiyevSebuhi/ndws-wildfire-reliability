import torch
from src.constants import PREV_FIRE_IDX
from src.models.ndws_band_context import NDWSBandContext
from src.models.unet import UNET


def test_ndws_context_identity_and_gradient():
    torch.manual_seed(12)
    model = UNET(in_channels=13, features=[4, 8, 16, 32], auxiliary_count=True).eval()
    x = torch.randn(2, 13, 64, 64)
    x[:, PREV_FIRE_IDX] = 0
    x[1, PREV_FIRE_IDX, 12, 12] = 1
    before = model(x).detach()
    model.band_context = NDWSBandContext(32)
    after = model(x)
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    after.square().mean().backward()
    grad = model.band_context.project.weight.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0


def test_empty_and_active_sources():
    block = NDWSBandContext(32)
    torch.nn.init.normal_(block.project.weight)
    x = torch.randn(2, 13, 64, 64)
    x[:, PREV_FIRE_IDX] = 0
    x[1, PREV_FIRE_IDX, 12, 12] = 1
    z = torch.randn(2, 32, 8, 8)
    out = block(z, x)
    assert torch.isfinite(out).all()
    assert torch.equal(out[0], z[0])
    assert not torch.equal(out[1], z[1])
    copy = NDWSBandContext(32)
    copy.load_state_dict(block.state_dict())
    torch.testing.assert_close(copy(z, x), out)
