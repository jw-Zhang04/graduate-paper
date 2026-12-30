"""Intervene separately on scores of allowed pairs and destination totals.
Can also be called on 5- or 6-class priors from other training streams.
"""
import numpy as np
def scale(K,pi,c,tol=2e-13):
    """For fully positive off-diagonal support and compatible, interior margins."""
    K=np.asarray(K,float);pi=np.asarray(pi,float);c=np.asarray(c,float)
    n=len(pi); E=~np.eye(n,dtype=bool)
    assert n>=3 and K.shape==(n,n) and (K[E]>0).all() and not K[~E].any()
    assert np.all(pi>0) and np.all(c>0) and np.all(pi+c<1) and abs(pi.sum()-1)<1e-12 and abs(c.sum()-1)<1e-12
    V=K.copy()
    for it in range(1,20001):
        V*=(pi/V.sum(1))[:,None]
        V*=c/V.sum(0)
        if abs(V.sum(1)/pi-1).max()<tol:break
    else:raise ArithmeticError("No convergence. Check zeros and margins.")
    P=V/pi[:,None]
    i,j=np.where(E)
    X=np.column_stack((np.eye(n)[i],np.eye(n)[j]))
    diff=np.log(P[E]/K[E])
    err=abs(diff-X@np.linalg.lstsq(X,diff,rcond=None)[0]).max()
    assert err<1e-9 and abs(pi@P-c).max()<1e-11
    return P,dict(iterations=it,rowerror=abs(P.sum(1)-1).max(),colerror=abs(pi@P-c).max(),logerror=err)
def design(rhos,pi):
    n=len(pi); R={'0':(1-np.eye(n))/(n-1),**rhos}
    for key in R:
        assert np.max(abs(R[key].sum(1)-1))<1e-11
    result={};meta=[]
    for a,base in R.items():
        for b,dest in R.items():
            name='R'+a+b
            P,m=scale(base,pi,pi@dest)
            if a==b:
                assert np.max(abs(P-base))<1e-11
                P=base
            result[name]=P
            m.update(loss=name,entropy=-pi@(P*np.log(P+np.eye(n))).sum(1),
                margin_tv=abs(pi@(P-R['0'])).sum()/2,mean_row_tv=pi@abs(P-R['0']).sum(1)/2)
            meta.append(m)
    return result,meta
def target(R,y,strength=.1):
    n=len(R)
    b=strength*(1-1/n)
    return ((1-b)*np.eye(n)+b*R)[y].astype('f')

