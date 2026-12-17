import numpy as np
import torch

from docs.wsts_v1_augmentation import reflect
from docs.wsts_temporal_pilot import load_windows
from src.models.fire_graph import source_edges


def test_wind_history_target_and_graph_geometry():
    x = torch.zeros(10,32,32)
    x[0,3,4] = 1
    x[1] = .1
    x[2:6,1,2] = torch.arange(4)
    x[6:10,3,4] = torch.tensor([.3,-.7,1.,.8])
    y = torch.zeros(32,32)
    y[3,4], y[6,8] = -1,1
    a,b = reflect(x,y)
    assert a[7,3,27] == .7 and x[7,3,4] == -.7
    assert b[3,27]==-1 and b[6,23]==1
    torch.testing.assert_close(a[2:6,1,29],x[2:6,1,2])
    torch.testing.assert_close(reflect(a,b),(x,y))
    _,edge,_ = source_edges(x[None],1,hour=True)
    _,mirrored,_ = source_edges(a[None],1,hour=True)
    expected = edge.reshape(4,4,5).flip(1)
    expected[...,1].neg_()
    torch.testing.assert_close(mirrored.reshape(4,4,5),expected)


class Offset:
    def integers(self,*args,**kwargs):
        return np.array([3,-4])


def test_shift_uses_real_pixels_and_only_current_sources(tmp_path):
    dates = np.arange(14) + np.datetime64("2021-01-01")
    fire = np.zeros((14,160,160),dtype=bool)
    fire[4,80,80] = True
    fire[3,70,70] = True
    fire[5,81,80] = True
    path = tmp_path/"2021_fire_x.npz"
    def read():
        np.savez(path,fire=fire,dates=dates)
        return load_windows((2021,),1,data_dir=tmp_path,crop_rng=Offset())
    x,y,_ = read()
    assert x[0,0,61,68] == 1 and x[0,1,61,68]==1
    assert x[0,5,51,58] == 1 and y[0,62,68]==1 and y[0,61,68]==-1
    fire[5] = False
    z,_,_ = read()
    np.testing.assert_array_equal(z[0],x[0])
    fire[4,16,80] = True
    fire[4,81,80] = True
    a,_,_ = read()
    assert a[0,0,0,64] == 1 and a[0,0].sum()==3
