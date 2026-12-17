import torch
from src.models.age_graph import AgeGraph
from src.models.historical_graph import HistoricalGraph


def test_last_detection_age_and_mask():
    m = AgeGraph()
    x = torch.zeros(1,10,16,16)
    x[0,2,0,0] = x[0,5,0,0] = x[0,2,1,1] = 1
    x[0,4,3,3] = x[0,0,3,3] = 1
    x[0,3,9,9] = 1
    h = m.extra_inputs(x,False)[:,:1]
    with torch.no_grad():
        m.age_logits.copy_(torch.tensor([.4,.8,1.2,1.6]).log())
    torch.testing.assert_close(m.patch_weights(x,h),torch.tensor([[1.,0.,0.,1.2]]))


def test_shuffle_only_changes_order_per_window():
    m = AgeGraph(shuffle=True)
    x = torch.zeros(5,10,16,16)
    for i in range(4):
        x[:,i+2,i,0] = 1
    x[1,3,0,1] = 1
    original = x.clone()
    d = m.day_masks(x)
    assert torch.equal(d.any(1),x[:,2:6].bool().any(1))
    assert (d != x[:,2:6].flip(1).bool()).flatten(1).any(1).all()
    assert torch.equal(m.day_masks(x.flip(0)),d.flip(0))
    assert torch.equal(original,x)


def test_age_starts_at_h2_and_learns():
    a = AgeGraph()
    h = HistoricalGraph()
    h.load_state_dict(a.state_dict(),strict=False)
    assert sum(p.numel() for p in a.parameters() if p.requires_grad)==21
    x = torch.zeros(2,10,32,32)
    x[0,2,2,2] = x[0,4,24,24] = 1
    f = torch.randn(2,16,4,4)
    with torch.no_grad():
        a.gain.bias.fill_(.3)
        h.gain.bias.fill_(.3)
    result = a.messages(f,x)
    torch.testing.assert_close(result,h.messages(f,x))
    assert not result[1].any()
    result.square().sum().backward()
    assert a.age_logits.grad.abs().sum()>0
