import torch
from src.models.fire_graph import distance_groups, source_edges, GraphUNet
from src.models.band_graph import BandGraph


def test_edges_at_boundaries_and_invalid():
    d2 = torch.tensor([[[0.,25.,26.,225.,226.,torch.inf]]])
    groups = distance_groups(d2)[0,0]
    assert groups.int().tolist()==[[1,1,0,0,0,0],[0,0,1,1,0,0],[0,0,0,0,1,0]]


def test_bands_before_truncation_and_attention():
    x = torch.zeros(2,10,40,40)
    x[1,0,3::8,3::8] = 1
    idx,edge,valid = source_edges(x,4,distance_bands=True)
    assert valid[1,12].reshape(3,4).sum(1).tolist()==[1,4,4]
    assert idx[1,12,valid[1,12]].unique().numel()==9
    assert (edge[1,12,8:,2]*40>15).all()
    model = BandGraph()
    model.audit = []
    out = model.messages(torch.randn(2,16,5,5),x)
    present,w = model.audit[0]
    assert not out[0].any() and not w[~present].any()
    torch.testing.assert_close(w[1].sum(-1),torch.ones(25))
    out.square().sum().backward()
    assert model.bias.grad.abs().sum()>0 and torch.isfinite(model.bias.grad).all()


def test_only_one_band_matches_reference():
    x = torch.zeros(1,10,16,16)
    x[0,0,1,1] = 1
    model,base = BandGraph(),GraphUNet()
    base.load_state_dict(model.state_dict(),strict=False)
    features = torch.randn(1,16,2,2)
    torch.testing.assert_close(model.messages(features,x),base.messages(features,x))


def test_horizontal_reflection_preserves_each_band_and_wind_projection():
    from docs.wsts_v1_augmentation import reflect
    x = torch.zeros(10,32,32)
    x[0,3,4] = x[0,5,11] = x[0,26,30] = 1.
    x[6],x[7] = .35,-.6
    flipped,_ = reflect(x,torch.zeros(32,32))
    _,edges,valid = source_edges(torch.stack((x,flipped)),4,distance_bands=True)
    mask = valid.reshape(2,4,4,3,4)
    assert mask[0,0,0].sum(-1).tolist()==[1,1,1]
    torch.testing.assert_close(mask[0].flip(1),mask[1])
    original,mirror = edges.reshape(2,4,4,3,4,4)
    expected = original.flip(1)
    expected[...,1].neg_()
    torch.testing.assert_close(expected[mask[1]],mirror[mask[1]])
