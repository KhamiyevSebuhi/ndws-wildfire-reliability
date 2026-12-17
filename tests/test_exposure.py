import numpy as np
from docs.wsts_exposure import budget,shared_splits


def test_equal_exposure_and_settings():
    a,b = budget(668),budget(798)
    assert (a.steps,b.steps)==(804,960)
    assert abs(8*a.steps/668-8*b.steps/798)<.02
    assert a.dropout==b.dropout==.15 and a.decay==b.decay
    assert a.steps==a.interval*4 and b.steps==b.interval*4


def test_shared_folds_exclude_every_day_of_held_events():
    ids = np.array([f"2019_fire_{i//2}" for i in range(798)])
    seen = np.zeros(566,int)
    for held,(a,b) in shared_splits(ids):
        seen += held
        assert not set(ids[:566][held]).intersection(ids[b])
        np.testing.assert_array_equal(a[:668],b[:668])
        assert a[566:668].all() and not a[668:].any() and b[668:].all()
    assert (seen==1).all()
