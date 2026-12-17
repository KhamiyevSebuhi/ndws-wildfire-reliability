import torch
from torch.nn import functional as F
from src.wsts_ranking import DistanceRankLoss, RankLoss


def test_separate_bands_and_boundaries():
    x = torch.zeros(1, 10, 1, 7)
    x[0, 1, 0] = torch.tensor([1/6, 1/7, 1/16, 1/17, 1/18, 1/19, 1/20])
    x[0, 2, 0, 5] = 1
    y = torch.tensor([[[1, 1, 0, 1, 0, 1, -1]]])
    z = torch.tensor([[[5., 2., 0., -1., 1., 3., 0.]]], requires_grad=True)
    w = torch.tensor(20.)
    valid = y != -1
    bce = F.binary_cross_entropy_with_logits(z[valid], y[valid].float(), pos_weight=w)
    obj = DistanceRankLoss(42)
    rank = (obj(z, y, x, w) - bce) / .25
    torch.testing.assert_close(rank, F.softplus(torch.tensor([-2., 2.])).mean())
    assert obj.counts["both"] == 1
    rank.backward()
    assert z.grad.flatten().sign().tolist() == [0,-1,1,-1,1,0,0]


def test_missing_pairs_and_single_band():
    x = torch.zeros(1, 10, 1, 2)
    x[0, 1, 0, 0] = .1
    y = torch.tensor([[[1, 0]]])
    z = torch.tensor([[[.5, -.5]]], requires_grad=True)
    w = torch.tensor(20.)
    obj = DistanceRankLoss(44)
    bce = F.binary_cross_entropy_with_logits(z, y.float(), pos_weight=w)
    torch.testing.assert_close(obj(z, y, x, w), bce)
    assert obj.empty == 1
    for value in (0., .1):
        x[:, 1] = value
        torch.testing.assert_close(obj(z, y, x, w), RankLoss("hybrid",44)(z,y,x,w))
    assert obj.counts == {"neither":1, "near":1, "far":1, "both":0}


def test_combination_matches_mean_loss_and_gradient():
    from src.wsts_ranking import CombinedRankLoss
    x = torch.zeros(1, 10, 1, 4)
    x[:,1,:,:2] = .1
    w = torch.tensor(20.)
    # Include a case with cross-band pairs only.
    for labels in ([1,0,1,0], [1,1,0,0], [0,0,0,0]):
        y = torch.tensor([[labels]])
        z = torch.tensor([[[3.,1.,-.5,-1.]]], requires_grad=True)
        expected = (DistanceRankLoss(42)(z,y,x,w)+RankLoss("hybrid",42)(z,y,x,w))/2
        actual = CombinedRankLoss(42)(z,y,x,w)
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(torch.autograd.grad(actual,z)[0],torch.autograd.grad(expected,z)[0])


def test_lower_coefficient_preserves_bce():
    x = torch.zeros(1,10,1,2)
    z = torch.zeros(1,1,2)
    y = torch.tensor([[[1,0]]])
    w = torch.tensor(20.)
    bce = F.binary_cross_entropy_with_logits(z,y.float(),pos_weight=w)
    torch.testing.assert_close(DistanceRankLoss(42,.1)(z,y,x,w),bce+.1*F.softplus(z).mean())
