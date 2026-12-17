import numpy as np
import torch
from torch.utils.data import TensorDataset
from src.missing_observations import censor, MaskedWindows, MODES
from src.models.band_graph import BandGraph


def inputs():
    x = np.ones((10,64,64),np.float32)
    x[[0,1,9]] = 0
    x[[0,9],1,1] = x[[0,9],61,61] = 1
    return x


def test_block_recomputes_distance_hour_and_keeps_target():
    x = inputs()
    out = censor(x,"block",np.random.default_rng(12))
    assert out[0].sum()==1 and x[0].sum()==2
    np.testing.assert_array_equal(out[0],out[9])
    np.testing.assert_array_equal(x[2:9],out[2:9])
    assert np.isclose(out[1][(x[0]>out[0])][0],1/(1+60*np.sqrt(2)))
    assert out[1][out[0]>0].item()==1


def test_empty_graph_no_distance_or_time_leakage():
    x = inputs()
    x[[0,9],1,1] = 0
    z = censor(x,"block",np.random.default_rng(0))
    assert not z[[0,1,9]].any()
    with torch.no_grad():
        assert torch.isfinite(BandGraph().eval()(torch.from_numpy(z[None]))).all()


def test_temporal_only_removes_one_history_day():
    x = inputs()
    y = censor(x,"temporal",np.random.default_rng(13))
    changed = np.flatnonzero((x!=y).any((1,2)))
    assert len(changed)==1 and 2<=changed[0]<=5 and not y[changed[0]].any()


def test_random_drop_and_label_identity():
    x = inputs()
    x[[0,1,9]] = 1
    out = censor(x,"random",np.random.default_rng(4))
    assert .70<out[0].mean()<.8
    assert np.array_equal(out[9],out[0])
    dataset = TensorDataset(torch.from_numpy(x[None]),torch.full((1,64,64),-1))
    runs = [MaskedWindows(dataset,k,48) for k in MODES]
    for _ in range(40):
        for r in runs:
            _,y = r[0]
            assert (y==-1).all()
    assert len({r.attempts for r in runs})==1 and runs[0].attempts>0
    assert dataset[0][0][0].min()==1


def test_block_ranking_uses_clean_distance_only_for_loss():
    from src.missing_observations import BlockRankingWindows
    from src.wsts_ranking import eligible
    x = torch.zeros(1,10,64,64)
    x[0,[0,9],32,32] = 1
    x[0,1,32,33] = .5
    y = torch.zeros(1,64,64)
    y[0,32,33] = 1
    data = TensorDataset(x,y)
    ranked = BlockRankingWindows(data,42)
    standard = MaskedWindows(data,"block",42)
    for _ in range(40):
        model_x,target,ref = ranked[0]
        expected,_ = standard[0]
        assert torch.equal(model_x,expected)
        assert torch.equal(ref,x[0]) and torch.equal(target,y[0])
        if not model_x[0].any():
            assert not model_x[[0,1,9]].any()
            assert eligible(model_x[None],y)[0,32,33]
            assert not eligible(ref[None],y)[0,32,33]
    assert 0 < ranked.empty == standard.empty < ranked.draws
