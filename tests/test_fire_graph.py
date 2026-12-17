import pytest
import torch

from src.models.fire_graph import GraphUNet, source_edges
from src.models.unet import UNET


def test_patch_geometry_and_padding():
    x = torch.zeros(3, 10, 16, 16)
    x[0, 0, 3:5, 3:5] = 1
    x[0, 7, 3:5, 3:5] = 2
    x[1, 0, 14, 14] = 1
    idx, edges, valid = source_edges(x, 4)
    assert valid.sum((1, 2)).tolist() == [4, 4, 0]
    assert (idx[0, :, 0] == 0).all() and (idx[1, :, 0] == 3).all()
    torch.testing.assert_close(edges[0, 1, 0], torch.tensor([0., .5, .5, 2.]))
    torch.testing.assert_close(edges[0, 0, 0], torch.zeros(4))
    net = GraphUNet()
    f = torch.randn(3, 16, 2, 2)
    msg = net.messages(f, x)
    assert msg[2].count_nonzero() == 0
    torch.testing.assert_close(msg[:1], net.messages(f[:1], x[:1]))


def test_four_nearest_distinct_sources():
    x = torch.zeros(1,10,32,32)
    x[0,0,::8,::8] = 1
    idx,_,valid = source_edges(x,4)
    assert valid.all() and set(idx[0,0].tolist()) == {0,1,4,5}


@pytest.mark.parametrize("mode", ["graph", "nearest", "local"])
def test_residual_path(mode):
    torch.manual_seed(42)
    base = UNET(in_channels=10, features=(16,32,64)).eval()
    torch.manual_seed(42)
    model = GraphUNet(mode).eval()
    x = torch.rand(2,10,32,32)
    x[:,0] = (x[:,0]>.98).float()
    with torch.no_grad():
        torch.testing.assert_close(model(x),base(x))
        model.project.weight.fill_(.01)
    model(x).square().mean().backward()
    for module in (model.embed,model.mix,model.project):
        assert all(torch.isfinite(p.grad).all() for p in module.parameters())
        assert any(p.grad.abs().sum()>0 for p in module.parameters())


def test_hour_edges_preserve_geometry():
    x = torch.zeros(1, 10, 16, 16)
    x[0, 0, 2, 2:4] = 1
    x[0, 9, 2, 2:4] = torch.tensor([.25, .75])
    idx, edges, valid = source_edges(x, 4, hour=True)
    old_idx, old_edges, old_valid = source_edges(x, 4)
    assert torch.equal(valid, old_valid) and torch.equal(idx,old_idx)
    torch.testing.assert_close(edges[...,:4],old_edges)
    torch.testing.assert_close(edges[...,4][valid],torch.full((4,),.5))
    torch.manual_seed(42)
    a = GraphUNet("graph")
    torch.manual_seed(42)
    b = GraphUNet("timed")
    f = torch.randn(1,16,2,2)
    torch.testing.assert_close(a.messages(f,x),b.messages(f,x))


@pytest.mark.parametrize("mode", ["concat", "attention"])
def test_graph_variants(mode):
    torch.manual_seed(42)
    baseline = GraphUNet().eval()
    torch.manual_seed(42)
    net = GraphUNet(mode).eval()
    x = torch.rand(2,10,32,32)
    x[0,0] = 0
    x[1,0] = (x[1,0] > .9).float()
    with torch.no_grad():
        torch.testing.assert_close(net(x),baseline(x))
        net.project.weight.fill_(.01)
        if mode=="concat":
            net.history[-1].weight.fill_(.01)
    net(x).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    if mode=="concat":
        assert net.daily[0].weight.grad.abs().sum()>0
    else:
        assert net.mix[-1].weight.grad[-1].abs().sum()>0
        assert net.messages(torch.randn(2,16,4,4),x)[0].count_nonzero()==0
