import numpy as np
import torch
from docs.wsts_h6 import EventSampler


def test_probabilities_and_uniform_limit():
    ids = ['a','b','b','b']
    for f,prob in [(0,[.25]*4),(.5,[.375]+[.625/3]*3),(1,[.5]+[1/6]*3)]:
        s = EventSampler(ids,f,42)
        np.testing.assert_allclose(s.p,prob)
        assert np.isclose(s.p.sum(),1)
    assert sorted(EventSampler(ids,0,42))==list(range(4))


def test_deterministic_and_exposure():
    ids = ['a']+['b']*3+['c']*8
    a,b = (EventSampler(ids,1,44) for _ in range(2))
    for _ in range(500):
        epoch = list(a)
        assert epoch==list(b)
        counts = np.bincount(epoch,minlength=len(ids))
        assert (abs(counts-len(ids)*a.p)<1.000001).all()
    np.testing.assert_allclose(a.draws/a.draws.sum(),a.p,atol=.004)


def test_budget_counts_only_consumed_windows():
    s = EventSampler(['a']+['b']*18,.5,45,batch_size=8)
    batches = torch.utils.data.DataLoader(range(19),sampler=s,batch_size=8,drop_last=True)
    assert len(list(batches))==2
    assert s.draws.sum()==16
