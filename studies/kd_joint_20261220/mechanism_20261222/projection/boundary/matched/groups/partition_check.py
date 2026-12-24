"""Small exact check of refinement, attainable two-step targets and the shift sensitivity bound."""
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from group_fit import teacher_parts, projected
from targets import SOFT, SMOOTH


def check():
    # Two real people. Each virtual group mixes the two. Unequal loss weights.
    t = pd.DataFrame(dict(person=[1,1,2,2],y=[0]*4,fold=[0]*4))
    v = t.assign(person=[3,4,3,4])
    w = np.array([.1,.2,.3,.4])
    one = np.eye(3)[t.y]
    s = (1-SMOOTH)*one+SMOOTH/3
    q = s.copy()
    delta = np.array([0,.002,-.002])
    q[0] += delta/w[0]
    q[2] -= delta/w[2]
    e = (q-(1-SOFT)*one)/SOFT
    assert e.min()>0
    parts = teacher_parts(e,t)
    virtual = projected(parts,v,w)[0]
    np.testing.assert_allclose(virtual,q,atol=1e-10,rtol=0)
    def means(x,groups):
        return np.vstack([np.average(x[i],axis=0,weights=w[i])
                          for i in groups.groupby("person").indices.values()])
    np.testing.assert_allclose(means(virtual-s,v),0,atol=1e-10)
    np.testing.assert_allclose(means(projected(parts,t,w)[0]-s,t),0,atol=1e-10)
    refined = t.assign(person=[1,2,3,3])
    np.testing.assert_allclose(means(projected(parts,refined,w)[0]-s,t),0,atol=1e-10)
    b = means(virtual-s,t)[t.person.values-1]
    bound = np.sqrt(w @ (b*b).sum(1))
    assert bound>0
    z = np.random.default_rng(1).normal(size=e.shape)
    def loss(x):
        return -w @ ((virtual-s)*log_softmax(x,axis=1)).sum(1)
    np.testing.assert_allclose(loss(z-b/bound)-loss(z),bound,atol=1e-12)
    print("Mixed groups, refinement and worst-case CE contrast checked",bound)


if __name__=="__main__":
    check()
