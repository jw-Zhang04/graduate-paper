"""A four-person analytic counterexample. No sensor data or neural fitting."""
from itertools import permutations

import numpy as np
from scipy.optimize import brentq

PEOPLE = np.array(list(permutations(range(4))))
Y = np.tile(np.arange(3),4)
X = np.array([0,0,2]*2+[1,1,2]*2)
P = np.tile([[.8,.05,.15],[.10,.83,.07],[.10,.10,.80]],(4,1))
P[[6,9]] = [.4,.15,.45]
B = np.array([1,1,-1,-1])[:,None]*[0,.04,-.04]


def logits(q,x):
    group = np.eye(x.max()+1)[x]
    tau = group.T@(q+.5*np.eye(3)[Y])/group.sum(0)[:,None]
    def root(t):
        def p(s):
            return np.sqrt(s*s+2*s*t)-s
        return p(brentq(lambda s:p(s).sum()-1,.25,1.01,xtol=1e-15))
    p = np.stack([root(t) for t in tau])
    np.testing.assert_allclose(p+.5*p*p/(p*p).sum(1,keepdims=True),tau,atol=1e-12,rtol=0)
    return 2*np.log(p)


def f1(z,order):
    cm = np.eye(3)[z[order].argmax(1)]
    return (2*cm.diagonal()/(1+cm.sum(0))).mean()


def example():
    np.testing.assert_allclose(B.sum(0),0)
    rows = []
    for mapping in PEOPLE:
        b = np.zeros_like(P)
        b[::3] = B[mapping]
        q = P+b
        assert (q>.01*P).all() and np.allclose(q.sum(1),1) and np.all(q[np.arange(12),Y]==P[np.arange(12),Y])
        def between(x):
            return (b*(logits(q,x)-logits(P,x))[x]).sum()/len(x)
        H = np.eye(3)[X].T@b/len(X)
        z = logits(q,X)
        assert z.argmax(1).tolist() in ([0,1,2],[1,1,2])
        rows.append([between(np.arange(12)),between(X),(H*H).sum(),
                     -np.sum(q*np.log(q))/12,np.sum(q*np.log(q/P))/12,
                     f1(z,[0,1,2]),f1(z,[1,0,2])])
    rows = np.array(rows)
    expected = rows.mean(0)
    diff = rows[0]-expected
    assert diff[0]<0<diff[1] and diff[3]>0>diff[4]
    np.testing.assert_allclose(diff[-2:],[-10/27,5/27],atol=1e-12)
    # Even conditional on a particular recipient and donor, the mean HH is unchanged.
    for i,j in np.ndindex(4,4):
        np.testing.assert_allclose(rows[PEOPLE[:,i]==j,2].mean(),expected[2],atol=1e-14)
    print("free_B tied_B HH entropy KL F1_A F1_B")
    print(np.stack([rows[0],expected,diff]))


if __name__=="__main__":
    example()
