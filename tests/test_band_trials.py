import torch
from src.models.band_trials import (tracks, priority, TemporalGraph, WindGraph,
                                    LearnedGraph, DynamicGraph)
from src.models.band_graph import BandGraph


def test_tracks_order_and_missing_day():
    x = torch.zeros(1,10,32,32)
    for day,channel in enumerate([2,3,4,5,0]):
        x[0,channel,4,2+2*day] = 1
    chain = tracks(x)[0,1].view(4,4)
    torch.testing.assert_close(chain,torch.tensor([[0.,.125,0.,1.]]*4))
    x[:,4] = 0
    assert not tracks(x)[0,1,4:].any()
    x[:,5] = 0
    x[0,5,31,31] = 1
    assert not tracks(x).any()


def test_wind_priority_and_distance():
    x = torch.zeros(1,10,16,16)
    x[:,0,1,1] = x[:,0,1,9] = x[:,5,1,9] = 1
    assert priority(x)[0,0]>priority(x)[0,1]
    edge = torch.zeros(2,4)
    edge[:,3] = torch.tensor([1.,-1.])
    g = WindGraph().edge_gate(torch.zeros(2,17),edge)
    assert g[0]>.5 and g[1]<.5
    graph = LearnedGraph()
    torch.testing.assert_close(graph.cuts(),torch.tensor([5.,15.]))
    graph.offset.data.copy_(torch.tensor([10.,-10.]))
    assert graph.cuts()[0]<graph.cuts()[1]


def test_models_empty_sources_gradients_and_initial_bands():
    x = torch.zeros(2,10,32,32)
    x[1,0,3::8,3::8] = 1
    x[1,5,2::8,2::8] = 1
    x[1,6] = 1
    features = torch.randn(2,16,4,4)
    for factory in [TemporalGraph, WindGraph, LearnedGraph, DynamicGraph]:
        model = factory()
        y = model.messages(features,x)
        assert not y[0].any() and y.isfinite().all()
        y.square().sum().backward()
        if factory is LearnedGraph:
            base = BandGraph()
            base.load_state_dict(model.state_dict(),strict=False)
            torch.testing.assert_close(y,base.messages(features,x))
            assert model.offset.grad.abs().sum()>0
        if factory is TemporalGraph:
            assert model.motion.weight.grad.abs().sum()>0
        if factory is WindGraph:
            assert model.strength.grad.abs()>0
