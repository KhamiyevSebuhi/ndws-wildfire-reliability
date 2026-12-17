import torch
from src.models.point_graph import BandGraph, PointGraph


def test_initial_logits_and_parameter_count():
    torch.manual_seed(42)
    base = BandGraph()
    torch.manual_seed(42)
    model = PointGraph()
    for key, value in base.state_dict().items():
        assert torch.equal(value, model.state_dict()[key])
    x = torch.randn(2,16,16,16)
    assert torch.equal(base.final_conv(x), model.output_logits(x,x))
    assert sum(p.numel() for p in model.head.parameters()) == 1633


def test_uncertain_only_and_ablation():
    model = PointGraph()
    with torch.no_grad():
        model.final_conv.weight.zero_()
        model.final_conv.weight[0,0] = 1
        model.final_conv.bias.zero_()
        model.head[-1].bias.fill_(1)
    x = torch.arange(100.).reshape(1,1,10,10).expand(-1,16,-1,-1)
    raw = model.final_conv(x)
    refined = model.output_logits(x,x)
    assert torch.equal((refined-raw).flatten(),(torch.arange(100)<5).float())
    refined.sum().backward()
    assert model.head[-1].bias.grad.item()==5
    model.refine = False
    assert torch.equal(model.output_logits(x,x),raw)
