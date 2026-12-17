import numpy as np
from docs.wsts_fold_diagnostics import breakdown


def test_held_fold_distance_partition_and_alerts():
    x = np.zeros((2,10,10,10),np.float32)
    x[:,1] = 1/16
    x[1,1] = 1/17
    y = np.zeros((2,10,10),np.int8)
    y[0,0,0] = y[1,0,0] = 1
    mask = np.ones_like(y,dtype=bool)
    scores = y.astype(np.float32)
    r = breakdown((x,y,np.array(["a","b"])),scores,y,mask)
    assert r["positives"]==2
    assert r["5to15"]["hits"]==r["over15"]["hits"]==1
    assert r["percentile"]["ap"]==1.
    assert r["empty_window_alert_fraction"]==0.
