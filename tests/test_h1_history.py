import numpy as np
from docs.wsts_h1_history import maps,fit,bce,logits


def test_residual_respects_history_and_current_and_displaces_without_wrap():
    x = np.zeros((2,10,64,64))
    x[0,0,0,1] = x[0,2,0,1] = 1
    x[1,5,1,44] = 1
    x[:,6:] = 1
    m = maps(x)
    assert not m["history"][0].any()
    assert m["union"][0,0,1] == 1
    assert m["history"][1,1,44] == m["shift"][1,1,12] == 1


def test_single_coefficient_optimization_and_empty_case():
    z = logits(np.array([.2,.1,.05,.05]))
    h = np.array([.5,0,.1,0])
    t = np.array([True,False,False,False])
    assert fit(z,h*0,t)==0
    for labels in (t,~t):
        a = fit(z,h,labels)
        assert -4<=a<=4
        assert bce(z+a*h,labels)<=bce(z,labels)


def test_calibration_separates_offset_from_proximity():
    from docs.wsts_h1_eval import adjusted
    z = np.zeros(20)
    h = np.repeat([0.,.5],10)
    t = np.array([True]+[False]*9+[True]*2+[False]*8)
    b,a = adjusted(z,h,t)
    np.testing.assert_allclose(b,np.log(20/9),atol=1e-6)
    np.testing.assert_allclose(a,2*np.log(9/4),atol=1e-6)
