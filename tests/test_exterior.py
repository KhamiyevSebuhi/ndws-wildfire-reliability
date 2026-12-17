import numpy as np
import torch
from src.models.exterior_graph import exterior_edges, ExteriorGraph, BandGraph


def test_crop_exclusion_and_single_external_source():
    active = np.zeros((32,32),bool)
    active[10,10] = True
    wind = np.zeros((3,32,32),np.float32)
    wind[1,11,7] = 1
    wind[2,11,7] = 1
    hour = np.zeros_like(active,dtype=float)
    hour[11,7] = 12
    assert not exterior_edges(active,wind,hour,8,8,16).any()
    active[11,7] = True
    edges = exterior_edges(active,wind,hour,8,8,16).reshape(4,64)[:,:32].reshape(4,4,8)
    assert (edges[:,0,7]==1).all() and not edges[:,1:].any()
    d = np.hypot(.5,4.5)
    np.testing.assert_allclose(edges[0,0],[.5/16,4.5/16,d/16,4.5/d,.5,1,1/(1+d),1])
    assert active.sum()==2


def test_no_exterior_matches_parent_even_after_training():
    model = ExteriorGraph().eval()
    base = BandGraph().eval()
    base.load_state_dict(model.state_dict(),strict=False)
    x = torch.zeros(2,11,32,32)
    x[:,0,4,5] = 1.
    x[1,10].view(-1,64)[:,7] = 1.
    with torch.no_grad():
        expected = base(x[:,:10])
        torch.testing.assert_close(model(x),expected)
        model.exterior[-1].bias.fill_(1)
        features = torch.randn(2,16,4,4)
        diff = model.messages(features,x)-base.messages(features,x[:,:10])
        assert not diff[0].any() and diff[1].abs().sum()>0


def test_edge_dropout_only_during_training():
    graph = ExteriorGraph(edge_dropout=1.)
    features = torch.randn(1,16,4,4)
    x = torch.zeros(1,11,32,32)
    with torch.no_grad():
        graph.exterior[-1].bias.fill_(1.)
    x[:,10].view(-1,64)[:,7] = 1
    assert not graph.train().messages(features,x).any()
    assert graph.eval().messages(features,x).abs().sum()>0


def test_partial_correction_preserves_far_and_boundary():
    from docs.wsts_near_only import correct
    s = np.ones(6)
    p = 1/(1+np.array([5.,6.,10.,15.,16.,25.]))
    z = correct(s,p,.25)
    assert z[1]>1 and z[3]<1
    np.testing.assert_array_equal(z[[0,2,4,5]],np.ones(4))
    np.testing.assert_array_equal(s,np.ones(6))
