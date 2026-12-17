import pytest
import torch
from src.wsts_ranking import RankLoss, MODES, eligible, soft_ap


def example():
    x = torch.zeros(1,10,1,6)
    x[0,1,0,2] = 1/6
    x[0,5,0,3] = 1
    x[0,1,0,5] = 1/7
    y = torch.tensor([[[1,0,1,0,-1,0]]])
    return x,y


def test_mask_and_ranking():
    x,y = example()
    assert eligible(x,y).flatten().tolist()==[True,True,False,False,False,True]
    for mode in ("pair","smooth_ap"):
        z = torch.zeros_like(y,dtype=torch.float,requires_grad=True)
        loss = RankLoss(mode,42)(z,y,x,torch.tensor(20.))
        loss.backward()
        assert z.grad.flatten().sign().tolist()==[-1,1,0,0,0,1]
        assert torch.allclose(loss, RankLoss(mode,42)(z+10,y,x,torch.tensor(20.)))


def test_precision_limit():
    # Positive ranks 1 and 3.
    p,n = torch.tensor([3.,1.]),torch.tensor([2.,0.])
    assert soft_ap(p,n,temperature=.01).item()==pytest.approx(5/6)
    assert soft_ap(p,n,negative_weight=2.)<soft_ap(p,n)


@pytest.mark.parametrize("mode",MODES)
def test_empty_and_hybrid(mode):
    x,y = example()
    z = torch.zeros_like(y,dtype=torch.float,requires_grad=True)
    obj = RankLoss(mode,42)
    y[y==1] = 0
    loss = obj(z,y,x,torch.tensor(20.))
    loss.backward()
    assert obj.empty==1 and torch.isfinite(z.grad).all()
    assert z.grad[0,0,4]==0
    assert bool(loss>0)==(mode=="hybrid")


def test_uniform_subsample_reproducible():
    t = torch.arange(5000)
    a,b = RankLoss("pair",47), RankLoss("smooth_ap",47)
    s = a.sample(t,4096)
    assert torch.equal(s,b.sample(t,4096))
    assert s.unique().numel()==4096

@pytest.mark.parametrize("weight",[0.,.05,.1,.25,.5])
def test_hybrid_weight_scales_only_ranking(weight):
    x,y = example()
    z = torch.tensor([[[.1,.2,.3,.4,.5,.6]]],requires_grad=True)
    w = torch.tensor(20.)
    valid = y!=-1
    bce = torch.nn.functional.binary_cross_entropy_with_logits(z[valid],y[valid].float(),pos_weight=w)
    rank = RankLoss("pair",42)(z,y,x,w)
    expected = bce + weight*rank
    actual = RankLoss("hybrid",42,rank_weight=weight)(z,y,x,w)
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(torch.autograd.grad(actual,z)[0],torch.autograd.grad(expected,z)[0])
    if weight==.25:
        assert torch.equal(actual,RankLoss("hybrid",42)(z,y,x,w))


@pytest.mark.parametrize("weight",[-1.,float("nan"),float("inf")])
def test_bad_weight(weight):
    with pytest.raises(ValueError):
        RankLoss("hybrid",42,weight)
