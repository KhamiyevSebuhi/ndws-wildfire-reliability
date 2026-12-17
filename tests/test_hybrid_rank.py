import numpy as np
from src.hybrid_rank import weighted,fit_heads,predict_head


def test_weight_endpoints_and_expert_boundary():
    s = np.array([0.,.2,.9])
    p = np.array([.1,1/16,.01])
    np.testing.assert_equal(weighted(s,p,0),s)
    np.testing.assert_equal(weighted(s,p,1),p)
    assert np.isfinite(weighted(s,p,.25)).all()
    params = dict(near=[1,0,0],far=[-1,0,0])
    np.testing.assert_equal(predict_head(s,p,params,True),[1,1,-1])


def test_fit_and_predict_both_regions():
    s = np.tile([.02,.04,.6,.8],8)
    p = np.repeat([.1,.01],16)
    heads = fit_heads(s,p,s>.1)
    for experts in (True,False):
        z = predict_head(s,p,heads,experts)
        assert np.isfinite(z).all()
        assert z[0]<z[3] and z[-4]<z[-1]
