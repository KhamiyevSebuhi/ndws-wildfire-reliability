import torch
from src.models.residual_gate import ResidualGate
from src.models.band_graph import BandGraph


def test_h4_initial_identity_and_frozen_stats():
    base = BandGraph().eval()
    x = torch.randn(2,10,32,32)
    x[:,0] = 0
    x[0,0,4,6] = 1
    with torch.no_grad():
        base.project.weight.normal_()
        for constant in (False,True):
            m = ResidualGate(constant)
            m.load_state_dict(base.state_dict(),strict=False)
            m.train()
            assert sum(p.numel() for p in m.parameters() if p.requires_grad)==(1 if constant else 17)
            assert all(not b.training for b in m.modules() if isinstance(b,torch.nn.BatchNorm2d))
            torch.testing.assert_close(m(x),base(x),rtol=0,atol=0)


def test_gate_locality_and_empty_graph():
    m = ResidualGate()
    f = torch.randn(2,16,4,4)
    x = torch.zeros(2,10,32,32)
    x[0,0,2,2] = 1
    with torch.no_grad():
        m.gain.weight[0,0] = 1
    g = m.scale(f)
    assert g.min()>0 and g.max()<2 and g.std()>0
    out = m.messages(f,x)
    assert not out[1].any()
    out.square().sum().backward()
    assert m.gain.weight.grad.abs().sum()>0
    assert all(p.grad is None for k,p in m.named_parameters() if not k.startswith("gain."))


def test_constant_control():
    m = ResidualGate(True)
    f = torch.randn(2,16,4,4)
    with torch.no_grad():
        m.gain.bias.fill_(-1.0986122886681098)
    torch.testing.assert_close(m.scale(f),torch.full_like(f[:,:1],.5))
