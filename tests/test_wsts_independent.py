import numpy as np
from docs.wsts_temporal_pilot import load_windows
from docs.wsts_independent_eval import paired_ap
from docs.wsts_risk_bootstrap import resample


def test_2020_original_timestamps(tmp_path):
    fire = np.zeros((14,128,128),bool)
    fire[4,64,64] = True
    fire[5,67,70] = True
    raw = np.zeros_like(fire,dtype=np.int16)
    raw[4,64,64] = 1942
    raw[5,67,70] = 2159
    np.savez(tmp_path/"2020_fire_1.npz",fire=fire,hhmm=raw,
             dates=np.arange("2020-01-01","2020-01-15",dtype="datetime64[D]"),
             wind=np.zeros((14,3,128,128),dtype=np.float32))
    x,y,_ = load_windows((2020,),1,data_dir=tmp_path,wind_dir=tmp_path,
                         hour_dir=tmp_path,original_hhmm=True)
    np.testing.assert_allclose(x[0,9,64,64],19/24)
    assert x[0,0,67,70]==0 and y[0,67,70]==1
    assert y[0,64,64]==-1


def test_blockwise_bootstrap_matches_old_implementation():
    rng = np.random.default_rng(2020)
    s = rng.integers(0,8000,(10,32,32))/8000
    mask = rng.random(s.shape)>.1
    y = rng.integers(0,2,s.shape)
    ids = np.arange(10)%4
    draws = rng.multinomial(4,[.25]*4,size=30).astype(float)
    np.testing.assert_allclose(paired_ap(s,y,mask,ids,draws),resample(s,y,mask,ids,draws))
