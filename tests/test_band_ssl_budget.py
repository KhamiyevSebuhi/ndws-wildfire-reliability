import torch
from docs.wsts_band_ssl_budget import recipe, BandGraph, STEPS
from docs.wsts_v1_ssl import hide_yesterday, transfer


def test_update_budget():
    direct,ssl = recipe(False),recipe(True)
    assert direct.steps == ssl.steps + STEPS == 1020
    assert direct.dropout == ssl.dropout == .15
    for cfg in (direct,ssl):
        assert cfg.interval * 4 == cfg.steps
        assert cfg.patience >= 4


def test_mask_and_band_transfer(tmp_path):
    x = torch.randn(2,10,8,8)
    masked, target = hide_yesterday(x)
    assert not masked[:,5].any()
    torch.testing.assert_close(target,x[:,5])
    masked[:,5] = target
    torch.testing.assert_close(masked,x)
    model = BandGraph()
    path = tmp_path/"backbone.pt"
    weights = {k:v for k,v in model.state_dict().items() if not k.startswith("final_conv.")}
    torch.save(weights,path)
    new = transfer(path,factory=BandGraph)
    assert not torch.equal(new.final_conv.weight,model.final_conv.weight)
    for k,v in weights.items():
        torch.testing.assert_close(new.state_dict()[k],v)
