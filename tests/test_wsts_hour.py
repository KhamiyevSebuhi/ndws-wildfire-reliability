import numpy as np
import pytest

from docs.wsts_temporal_pilot import load_windows
from docs.wsts_detection_hour import permute


@pytest.mark.parametrize("year,values", [(2019,(842,1942)),(2023,(8,19))])
def test_hour_channel(tmp_path,year,values):
    name = f"{year}_fire_example.npz"
    dates = np.arange(14) + np.datetime64(f"{year}-08-01")
    fire = np.zeros((14,128,128),dtype=bool)
    fire[4,60,60:62] = True
    fire[5,75,75] = True
    wind = np.zeros((14,3,128,128),dtype=np.float32)
    np.savez(tmp_path/name,dates=dates,fire=fire,wind=wind)
    hours = tmp_path/"times"
    hours.mkdir()
    raw = np.zeros_like(fire,dtype=np.int16)
    raw[4,60,60:62] = values
    raw[5,75,75] = values[1]
    np.savez(hours/name,hhmm=raw,dates=dates)
    args = dict(data_dir=tmp_path,wind_dir=tmp_path)
    base,y,_ = load_windows((year,),1,**args)
    x,target,_ = load_windows((year,),1,hour_dir=hours,**args)
    np.testing.assert_array_equal(x[:,:9],base[:,:9])
    np.testing.assert_array_equal(y,target)
    np.testing.assert_allclose(x[0,9,60,60:62],np.array([8,19])/24)
    assert x[0,9,75,75]==0 and target[0,75,75]==1
    before = x.copy()
    permute(x)
    np.testing.assert_array_equal(np.sort(x[:,9].reshape(2,-1)),np.sort(before[:,9].reshape(2,-1)))
    np.testing.assert_array_equal(x[:,:9],before[:,:9])
    assert not x[:,9][x[:,0]==0].any()
    raw[4,60,60] = 0
    np.savez(hours/name,hhmm=raw,dates=dates)
    with pytest.raises(ValueError,match="Detection grid"):
        load_windows((year,),1,hour_dir=hours,**args)
