"""Standalone adapter for labels from validation_20261229. Does not modify the repository.
Inputs have to come from *one* outer-training stream (one schedule and seed), never a score file.
"""
import numpy as np
from factors import design,target
from entropy_math import entropy_matched

def cross_prior(y,w,prior3,prior6,eps=.1):
    """Accept the two existing expanded label matrices in identical order and the loss weights.
    Row axis a in R_ab identifies the pair association, b the destination margins. 0 = uniform.
    E33,E36 are optional entropy controls with a three-axis source, one scalar from six axes.
    """
    y=np.asarray(y).reshape(-1)
    w=np.asarray(w,dtype=float).reshape(-1)
    assert y.size==w.size and (w>0).all() and np.issubdtype(y.dtype,np.integer)
    k=int(y.max())+1
    pi=np.bincount(y,w);pi/=pi.sum()
    assert (pi>0).all() and k>=3 and 0<eps<1
    rho={}
    for label,p in [('3',prior3),('6',prior6)]:
        q=np.asarray(p,dtype=float).reshape(-1,k)
        assert len(q)==len(y)
        r=np.stack([q[np.flatnonzero(y==j)[0]] for j in range(k)])
        assert np.max(abs(r[y]-q))<1.e-6, 'Inputs must be class-constant Prior targets, not SFixed targets.'
        assert abs(r.diagonal()-(1-eps*(1-1/k))).max()<1.e-6
        np.fill_diagonal(r,0)
        rho[label]=r/r.sum(1,keepdims=True)
    cells,diagnostics=design(rho,pi)
    for b in ['3','6']:
        R=cells['R6'+b]
        try:gamma,C=entropy_matched(cells['R3'+b],R,pi,pi@R)
        except (ValueError,ArithmeticError):
            diagnostics.append(dict(loss='E3'+b,status='infeasible within bracket'))
            continue
        diagnostics.append(dict(loss='E3'+b,gamma=gamma))
        cells['E3'+b]=C
    return {key:target(C,y,eps) for key,C in cells.items()},diagnostics

