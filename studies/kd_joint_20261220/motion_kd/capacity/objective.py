"""Reference calculations for (1-a) CE(y,z) + 4a CE(q,z/2), in nats per window."""
import numpy as np
from scipy.special import logsumexp, log_softmax


def normalized(values):
    q = values.astype(float)
    assert np.isfinite(q).all() and q.min()>0
    np.testing.assert_allclose(q.sum(1),1,atol=1e-7)
    return q/q.sum(1,keepdims=True)


def kl(p,log_s):
    return (p*(np.log(p)-log_s)).sum(1)


def split_kl(q,log_s,y):
    idx = np.arange(len(y)),y
    p = q[idx]
    log_others = log_s.copy()
    log_others[idx] = -np.inf
    total = kl(q,log_s)
    binary = p*(np.log(p)-log_s[idx])+(1-p)*(np.log1p(-p)-logsumexp(log_others,axis=1))
    assert min(binary.min(),(total-binary).min())>-1e-10
    return total,binary,total-binary


def optimum(q,y,a):
    # r = softmax(z/2), s = sum(r**2). The positive quadratic roots increase with s.
    idx = np.arange(len(y)),y
    target = 2*a*q
    target[idx] += 1-a
    low,high = np.full((len(y),1),1/q.shape[1]),np.ones((len(y),1))
    for _ in range(40):
        s = (low+high)/2
        r = target/(a+np.sqrt(a*a+(1-a)*target/s))
        smaller = r.sum(1,keepdims=True)<1
        low,high = np.where(smaller,s,low),np.where(smaller,high,s)
    r /= r.sum(1,keepdims=True)
    p = r*r/(r*r).sum(1,keepdims=True)
    np.testing.assert_allclose((1-a)*p+2*a*r,target,atol=2e-12,rtol=0)
    np.testing.assert_array_equal(r.argmax(1),target.argmax(1))
    bound = -(1-a)*np.log(p[idx])+4*a*kl(q,np.log(r))
    return p,r,bound


if __name__=="__main__":
    rng = np.random.default_rng(111)
    y = rng.integers(6,size=300)
    q = normalized(rng.dirichlet([.2]*6,len(y))+1e-8)
    z = rng.normal(size=q.shape)*4
    log_s = log_softmax(z/2,axis=1)
    total,binary,other = split_kl(q,log_s,y)
    mask = np.arange(6)!=y[:,None]
    t = q[mask].reshape(-1,5)
    u = log_softmax(log_s[mask].reshape(-1,5),axis=1)
    np.testing.assert_allclose(t.sum(1)*kl(t/t.sum(1,keepdims=True),u),other,atol=1e-12)
    for a in (.25,.50):
        p,r,bound = optimum(q,y,a)
        log_p = log_softmax(z,axis=1)
        actual = -(1-a)*log_p[np.arange(len(y)),y]+4*a*total
        excess = (1-a)*kl(p,log_p)+4*a*kl(r,log_s)
        np.testing.assert_allclose(actual-bound,excess,atol=1e-10,rtol=0)
        assert (p.argmax(1)==y).all() == (a==.25)
    print("KL decomposition, optimality and excess verified.")
