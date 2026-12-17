import numpy as np
from src.wsts_ensemble import candidates, blend
from docs.wsts_ensemble_select import select


def test_ensemble_grid():
    grid = candidates()
    assert list(grid)==["E1","E2","E3","E4"]
    for name,weights in grid.items():
        for near,far in weights:
            assert min(*near,*far)>=0
            np.testing.assert_allclose([sum(near),sum(far)],1.)
            assert (near!=far)==(name=="E4")
            if name=="E1":
                assert near[2]==0
            if name=="E2":
                assert near[1]==0


def test_distance_weights():
    x = [np.array([1.,1.]),np.array([.25,.25]),np.array([.5,.5])]
    s = blend(x,np.array([False,True]),[[.2,.4,.4],[.5,.25,.25]])
    np.testing.assert_allclose(s,[.5,.6875])


def test_held_year_cannot_change_own_weight():
    values = np.array([[.1,.7],[.3,.2],[.5,.4],[.4,.3]])
    assert select(values)["index"]==1
    assert select(values)["held"][0]["index"]==0
    values[0] = [1,0]
    assert select(values)["held"][0]["index"]==0
