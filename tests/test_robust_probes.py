import numpy as np
import torch
from docs.wsts_robust_probe import Probe
from docs.wsts_robust_allocation import allocate
from docs.wsts_robust_history import proximity
from docs.wsts_robust_density import density


def test_history_empty_and_five_pixel_boundary():
    a = np.zeros((2,8,8), bool)
    a[0,0,0]=True
    z = proximity(a)
    assert z[0,3,4]==1/6 and z[0,3,5]<1/6 and not z[1].any()


def test_density_uses_fire_only_and_preserves_lags():
    a = np.zeros((1,10,8,8),np.float32)
    a[:,5,2,2]=1
    a[:,2,2,2]=1
    a[:,6:]=1
    assert not density(a,False).any()
    assert density(a,True)[0,2,2]==.5625


def test_capacity_and_zero_groups():
    np.testing.assert_array_equal(allocate(np.array([0,0,0,2]),3),[2,0,1])


def test_long_edges_only_removed():
    a = torch.zeros(1,10,32,32)
    a[:,0,1,1]=1
    m = Probe()
    orig = m.edges(a)[2]
    m.probe = "no_long"
    after = m.edges(a)[2]
    assert orig[...,8:].any() and not after[...,8:].any()
    assert torch.equal(orig[...,:8],after[...,:8])
