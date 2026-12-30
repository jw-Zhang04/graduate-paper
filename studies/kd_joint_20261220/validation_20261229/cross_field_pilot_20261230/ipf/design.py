"""Independent implementation of the two swapped margins and the matched-entropy controls."""
from itertools import combinations
import numpy as np
from scipy.optimize import brentq

def entropy(P,p):
    m=P>0; out=np.zeros_like(P);out[m]=-P[m]*np.log(P[m])
    return float(p@out.sum(1))

def project(K,p,c,tol=1e-13):
    k=len(p);m=~np.eye(k,dtype=bool);K=np.asarray(K,float)
    if not (K.shape==(k,k) and (K[m]>0).all() and (K[~m]==0).all() and
        min(p)>0 and min(c)>0 and max(p+c)<1 and max(abs(p.sum()-1),abs(c.sum()-1))<1e-11):
        raise ValueError('incompatible design')
    P=K.copy()
    for it in range(1,20001):
        P/=P.sum(1,keepdims=True)
        P*=c/(p@P)
        if abs(P.sum(1)-1).max()<tol:break
    else: raise ArithmeticError('IPF did not converge')
    i,j=np.where(m);X=np.c_[np.eye(k)[i],np.eye(k)[j]]
    score=np.log(P[m])-np.log(K[m]);err=np.max(np.abs(score-X@np.linalg.lstsq(X,score,rcond=None)[0]))
    # Direct log cross ratios for all valid rectangles, independent of the additive residual.
    log=np.zeros((k,k));log[m]=score
    cross=max(abs(log[i,j]+log[h,b]-log[h,j]-log[i,b]) for i,h in combinations(range(k),2)
        for j,b in combinations(range(k),2) if len({i,h,j,b})==4)
    diag=dict(iterations=it,row_err=float(abs(P.sum(1)-1).max()),margin_err=float(abs(p@P-c).max()),
              log_additive_err=float(err),log_cross_err=float(cross))
    assert max(err,cross)<1e-9 and diag['row_err']<2e-12 and diag['margin_err']<2e-12
    return P,diag

def generate(y,w,known,eps=.1):
    y=np.asarray(y);w=np.asarray(w,float)
    k=max(y)+1;pi=np.bincount(y,w,minlength=k);pi/=pi.sum()
    mask=~np.eye(k,dtype=bool); one=np.eye(k);b=eps*(1-1/k)
    inputs={};mats={};diagn={};targets={}
    for n in ('3','6'):
        raw=known['Prior'+n]; r=raw[[np.flatnonzero(y==i)[0] for i in range(k)]].astype(float)
        np.testing.assert_array_equal(r[y].astype('f'),raw)
        assert np.max(abs(r.diagonal()-(1-b)))<1e-7
        np.fill_diagonal(r,0);r/=r.sum(1,keepdims=True);inputs[n]=r
    for s1,s2 in (('3','3'),('6','3'),('3','6'),('6','6')):
        name='R'+s1+s2
        K=inputs[s1];c=pi@inputs[s2]; P,entry=project(K,pi,c)
        if s1==s2:
            assert abs(P-K).max()<1e-11
            P=K
        mats[name]=P
        q=((1-b)*one+b*P).astype('f')[y]
        if s1==s2:
            anchor=known['Prior'+s1]
            entry.update(anchor_reround_max=float(abs(q-anchor).max()),anchor_reround_bitwise=bool(np.array_equal(q,anchor)))
            assert abs(q-anchor).max()<2e-8
            q=anchor
        targets[name]=q
        entry.update(gamma=1.,entropy=entropy(P,pi),status='ok')
        diagn[name]=entry
    for s in ('3','6'):
        key='E3'+s;A=mats['R3'+s];B=mats['R6'+s];c=pi@B;H=entropy(B,pi)
        def compute(g):
            K=np.zeros_like(A);K[mask]=np.exp(g*np.log(A[mask]))
            return project(K,pi,c)
        def eq(g):return entropy(compute(g)[0],pi)-H
        hi=1.
        while eq(hi)>1e-10 and hi<8:hi*=1.5
        if eq(hi)>1e-10 or eq(0)<-1e-10:
            diagn[key]=dict(status='no_entropy_match_in_fixed_bracket',h_target=H,hi=hi,a=eq(0),b=eq(hi));continue
        gamma=hi if abs(eq(hi))<=1e-10 else 0. if abs(eq(0))<=1e-12 else brentq(eq,0,hi,xtol=1e-11)
        P,entry=compute(gamma);mats[key]=P
        entry.update(status='ok',gamma=float(gamma),entropy=entropy(P,pi),entropy_error=abs(entropy(P,pi)-H),
                     h_target=H,bracket_hi=hi,conditional_TV_vs6=float(.5*pi@abs(P-B).sum(1)))
        assert entry['entropy_error']<2e-9 and np.max(abs(pi@P-c))<1e-11
        diagn[key]=entry;targets[key]=((1-b)*one+b*P).astype('f')[y]
    for name,P in mats.items():
        Q=targets[name];assert Q.dtype==np.float32 and np.max(abs(Q.sum(1,dtype=float)-1))<1.2e-7
        assert np.max(np.abs(P[~mask]))==0 and (P[mask]>0).all()
        assert np.max(np.abs(np.diag(((1-b)*one+b*P))-(1-b)))<1e-12
    return {s:targets[s] for s in ('R63','R36','E33','E36') if s in targets},pi,mats,diagn

def selftest():
    from itertools import product
    for k,seed in product((5,6),(11,43)):
        rng=np.random.default_rng(seed);y=np.tile(np.arange(k),68);w=rng.uniform(.5,2,len(y));b=.1*(1-1/k)
        known={}
        for s in ('3','6'):
            P=rng.uniform(.1,1,(k,k));np.fill_diagonal(P,0);P/=P.sum(1,keepdims=True)
            known['Prior'+s]=((1-b)*np.eye(k)+b*P).astype('f')[y]
        tg,pi,ms,dg=generate(y,w,known); assert len(tg)==4
        for s in ('3','6'):
            assert np.array_equal(known['Prior'+s][0]==known['Prior'+s][0],np.ones(k,dtype=bool))
            assert dg['E3'+s]['entropy_error']<1e-9
        # Uniform three-axis association cannot match a sufficiently concentrated six-axis teacher.
        U=(1-np.eye(k))/(k-1);known['Prior3']=((1-b)*np.eye(k)+b*U).astype('f')[y]
        tg,pi,ms,dg=generate(y,w,known);assert 'E33' not in tg and 'E36' not in tg
    return 'passed K=5/6, 2 seeds, feasible/infeasible, endpoint, cross-ratio, row/column/entropy checks'
