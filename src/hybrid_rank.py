"""Pixel ranking by proximity and neural score, only in the far unseen region."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

GRID = (0.,.05,.10,.25,.50,.75,1.)


def weighted(s,p,w):
    # A monotone transform of each input, combined on a log scale.
    if w==0:
        return s
    if w==1:
        return p
    return (1-w)*np.log(np.maximum(s,1e-12))+w*np.log(np.maximum(p,1e-12))


def features(s,p):
    return np.column_stack((np.ones(len(s)),np.log(np.maximum(s,1e-12)),
                            np.log(np.maximum(p,1e-12))))


def logistic(s,p,y):
    # Keep every positive and an inverse-probability weighted sample of negatives.
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    if not len(pos) or not len(neg):
        raise ValueError("Both classes required")
    sample = np.random.default_rng(2026).choice(neg,min(100000,len(neg)),replace=False)
    ix = np.r_[pos,sample]
    x = features(s[ix],p[ix])
    weight = np.ones(len(ix))
    weight[len(pos):] = len(neg)/len(sample)
    target = y[ix].astype(float)

    def objective(beta):
        z = x@beta
        error = weight*(expit(z)-target)
        loss = weight@(np.logaddexp(0,z)-target*z)
        return (loss+.5*(beta[1:]@beta[1:]))/len(pos), (x.T@error+np.r_[0.,beta[1:]])/len(pos)

    init = np.array([np.log(len(pos)/len(neg)),0.,0.])
    fit = minimize(objective,init,jac=True,method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x.tolist()


def fit_heads(s,p,y):
    near = p>=1/16
    return {k:logistic(s[m],p[m],y[m]) for k,m in
            (("global",np.ones_like(near)),("near",near),("far",~near))}


def predict_head(s,p,params,experts=False):
    def score(k):
        a,b,c = params[k]
        return a+b*np.log(np.maximum(s,1e-12))+c*np.log(np.maximum(p,1e-12))
    if experts:
        return np.where(p>=1/16,score("near"),score("far"))
    return score("global")
