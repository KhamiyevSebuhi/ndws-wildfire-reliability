import torch
from src.models.historical_graph import HistoricalGraph
from src.models.band_graph import BandGraph


def sample():
    x = torch.zeros(2,10,32,32)
    x[:,0,5,5] = x[:,2,5,5] = 1
    x[0,4,17,18] = 1
    x[:,6:8] = 9
    return x


def test_historical_source_mask():
    x = sample()
    h = HistoricalGraph.extra_inputs(x,False)
    assert h.sum()==1 and h[0,0,17,18]==1
    assert torch.equal(HistoricalGraph.extra_inputs(x,True)[:,0],x[:,0])


def test_identity_freezing_and_empty_history():
    x = sample()
    base = BandGraph().eval()
    model = HistoricalGraph()
    model.load_state_dict(base.state_dict(),strict=False)
    model.train()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==17
    assert all(not m.training for m in model.modules() if isinstance(m,torch.nn.BatchNorm2d))
    with torch.no_grad():
        torch.testing.assert_close(model(x),base(x),rtol=0,atol=0)
        model.gain.bias.fill_(1)
        f = torch.randn(2,16,4,4)
        diff = model.messages(f,x)-base.messages(f,x)
        assert diff[0].abs().sum()>0 and not diff[1].any()
        x[:,1] = 1
        assert torch.equal(model.messages(f,x),base.messages(f,x))
    x[:,1] = 0
    model.messages(f,x).sum().backward()
    assert model.gain.weight.grad.abs().sum()>0
    assert all(p.grad is None for k,p in model.named_parameters() if not k.startswith("gain."))
