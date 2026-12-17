"""Convex, pixel-aligned ensembles. Member order is H14.1, H13.3, H14.4."""
import numpy as np


def candidates():
    pair = (.5,.2,.4,.6,.8)
    triple = [(1/3,)*3]+[(i/5,j/5,(5-i-j)/5) for i in range(1,4) for j in range(1,5-i)]
    def split(a):
        return (a,(1-a)/2,(1-a)/2)
    return {
        "E1":[((a,1-a,0),)*2 for a in pair],
        "E2":[((a,0,1-a),)*2 for a in pair],
        "E3":[(w,w) for w in triple],
        "E4":[(split(a),split(b)) for a in (.2,.5,.8) for b in (.2,.5,.8) if a!=b]
    }


def blend(scores,far,weights):
    def mix(w):
        return sum(a*s for a,s in zip(w,scores,strict=True) if a)
    near,distant = weights
    normal = mix(near)
    return normal if near==distant else np.where(far,mix(distant),normal)
