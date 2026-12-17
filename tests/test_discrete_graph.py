import torch
from src.models.discrete_graph import route, DiscreteGraph


def test_available_edges_and_straight_through_gradient():
    n = torch.arange(9)[:,None]
    valid = torch.arange(8)[None,:] < n
    logits = torch.arange(4.).repeat(9,1).requires_grad_()
    weights,degree = route(logits,valid)
    assert degree.tolist()==list(range(9))
    assert torch.all(weights.sum(-1)==1)
    assert torch.all((weights==0)|(weights==1))
    (weights*torch.arange(4.)).sum().backward()
    assert logits.grad.isfinite().all() and logits.grad[-1].abs().sum()>0


def test_initial_four_and_empty_graph():
    model = DiscreteGraph()
    x = torch.zeros(2,10,32,32)
    x[1,0,::8,::8] = 1
    features = torch.randn(2,16,4,4)
    model.audit = []
    y = model.messages(features,x)
    assert not y[0].any()
    assert (model.audit[0][1,:,1]==4).all()
    y.sum().backward()
    assert model.router.weight.grad.abs().sum()>0
    with torch.no_grad():
        model.router.bias[0] = 1
    model.messages(features,x)
    assert (model.audit[1][1,:,1]==1).all()
