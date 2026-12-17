import torch
from torch.utils.data import TensorDataset
from src.spatial_shift import DIRECTIONS, ShiftWindows, translate, BlurPool, BlurGraph, BandGraph


def test_registered_pixels_and_padding():
    x = torch.arange(60).reshape(2,5,6)
    for dy,dx in DIRECTIONS:
        y = translate(x,dy,dx,-1)
        assert (y==-1).sum()==2*(6 if dy else 5)
        z = translate(y,-dy,-dx,-1)
        assert torch.equal(z[:,1:-1,1:-1],x[:,1:-1,1:-1])


def test_shift_training_alignment():
    y = torch.arange(64).view(1,8,8)
    x = y[:,None].expand(1,10,8,8).float()
    ds = ShiftWindows(TensorDataset(x,y),42)
    for _ in range(100):
        a,b = ds[0]
        assert torch.equal(a,b.clamp_min(0).expand_as(a).float())
    assert min(ds.counts)>0
    assert y.min()==0


def test_blur_pool():
    x = torch.ones(2,3,16,16,requires_grad=True)
    y = BlurPool()(x)
    assert y.shape==(2,3,8,8)
    assert torch.all(y==1)
    y.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert sum(p.numel() for p in BandGraph().parameters())==sum(p.numel() for p in BlurGraph().parameters())


def test_blur_graph_starts_with_identical_trainable_weights():
    torch.manual_seed(48)
    base = BandGraph()
    torch.manual_seed(48)
    blur = BlurGraph()
    assert set(blur.state_dict()) - set(base.state_dict()) == {"pool.kernel"}
    for key, tensor in base.state_dict().items():
        assert torch.equal(tensor, blur.state_dict()[key])
    assert not list(blur.pool.parameters())


def test_blur_pool_preserves_channel_separation():
    x = torch.zeros(2,3,12,12)
    x[:,1,4,4] = 1
    out = BlurPool()(x)
    assert not out[:,[0,2]].any()
    assert torch.equal(out[0],out[1])
    torch.testing.assert_close(out[0,1].sum(),torch.tensor(1.))
