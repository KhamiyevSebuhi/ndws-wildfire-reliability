import numpy as np
from docs.wsts_band_regularization_cv import event_folds
from docs.wsts_band_regularization import CONFIGS
from dataclasses import replace


def test_folds_keep_events_intact_and_balance_years():
    ids = np.repeat(["%d_fire_%d"%(year,i) for year in (2019,2021) for i in range(7)],2)
    masks = list(event_folds(ids))
    assert len(masks)==3
    assert np.all(np.sum(masks,axis=0)==1)
    for held in masks:
        assert set(ids[held]).isdisjoint(ids[~held])
        assert {i[:4] for i in ids[held]}=={"2019","2021"}
    np.testing.assert_array_equal(masks,list(event_folds(ids)))


def test_matched_hyperparameters():
    assert CONFIGS["drop30"]==replace(CONFIGS["control"],dropout=.30)
    assert CONFIGS["decay"]==replace(CONFIGS["control"],decay=.01)
