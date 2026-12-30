import numpy as np
from scipy.optimize import brentq
from factors import scale
def he(R,pi):
    return -pi@(R*np.log(R+np.eye(len(pi)))).sum(1)
def entropy_matched(R3,R6,pi,c):
    """Match average conditional entropy, not each row entropy. Return the scale and matrix."""
    targetH=he(R6,pi)
    def f(gamma):
        mat=np.where(R3>0,np.maximum(R3,1.e-100)**gamma,0)
        return scale(mat,pi,c)[0]
    def loss(g):return he(f(g),pi)-targetH
    upper=1.
    while loss(upper)>1.e-10 and upper<8:upper*=1.5
    if loss(upper)>1.e-10:raise ValueError('No feasible entropy in bracket')
    if abs(loss(upper))<1.e-10:return upper,f(upper)
    root=brentq(loss,0,upper,xtol=1e-11)
    return root,f(root)
