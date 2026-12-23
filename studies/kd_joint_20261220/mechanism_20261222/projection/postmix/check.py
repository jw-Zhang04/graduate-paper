"""Independent optimization in one variable per difficulty level plus one slope."""
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from frontier import frontier, protect


def solve(ell, weight):
    ell = np.array(ell, float)
    a = np.asarray(weight) / sum(weight)
    c = brentq(lambda c: a @ expit(ell+c) - .16, -50, 50)
    p = .5 * expit(ell+c)
    return a, p, frontier(ell, a, p, .5)


def check(ell, w):
    a, p, (r0, rm, m, rv, v) = solve(ell, w)
    ell = np.asarray(ell)
    steps = np.diff(ell)
    assert np.all(steps > 0)
    beta, var = a @ p, a @ (p - a @ p)**2
    drop = (v-p).max()/2
    rc, bounded = frontier(ell,a,p,.5,drop)[3:]
    assert r0 < rc < rv and abs((bounded-p).max()-drop) < 1e-11
    assert np.array_equal(frontier(ell,a,p,.5,0)[-1], p)
    errors = []
    for target, rho, mode in [(m, rm, "M"), (v, rv, "equal"),
                              (bounded, rc, "bounded"),
                              (protect(ell,a,p,r0), r0, "floor"),
                              (protect(ell,a,p,(r0+rv)/2), (r0+rv)/2, "floor")]:
        def eq(z):
            x = expit(z[:-1])
            residual = [a @ x/beta-1]
            if mode != "M":
                residual.append(a @ (x - beta)**2/var-1)
            if mode == "floor":
                residual.append(z[-1]-rho)
            return residual

        def limits(z):
            diff = np.diff(z[:-1])
            caps = np.minimum(p[-1],p+drop) if mode=="bounded" else p[-1]
            return np.r_[diff - z[-1]*steps, steps - diff, logit(caps)-z[:-1]]

        result = minimize(lambda z: z[-2] if mode=="floor" else -z[-1], np.r_[logit(p),r0],
                          method="SLSQP", constraints=[dict(type="eq",fun=eq),dict(type="ineq",fun=limits)],
                          options=dict(ftol=1e-12, maxiter=300))
        assert result.success, result.message
        errors.append(np.max(abs(np.r_[expit(result.x[:-1])-target, result.x[-1]-rho])))
        assert errors[-1] < 2e-7
    return errors


if __name__ == "__main__":
    for t in ([0,0], [-2,1,1], [-2,0,1,1], [-2,-1,-1,0,1,1]):
        a, p, (r0,rm,m,rv,v) = solve(t, np.arange(1,len(t)+1))
        if len(set(t)) <= 3:
            assert np.array_equal(protect(np.array(t),a,p,r0),p)
        if len(set(t)) == 1:
            assert np.isnan(rv)
        elif len(set(t)) < 4:
            assert r0 == rv and np.array_equal(p,v)
        else:
            assert r0 < rv < rm and v[-1] == v[-2] and v[1] == v[2]

    t = 1 + np.arange(4)*1e-8
    a,p,(r0,rm,m,rv,v) = solve(t,np.ones(4))
    assert r0 == rv == rm and np.array_equal(protect(t,a,p,r0),p)
    # Higher minimum retention need not imply a larger weighted average logit gap.
    t = [-2.25,-2,-.75,-.5,2]
    w = [1,10,10,20,1]
    a, p, (r0,rm,m,rv,v) = solve(t, w)
    coef = a * (2*a.cumsum() - 1 - a)
    assert rv > r0 and coef @ logit(v) < coef @ logit(p)
    errors = check(t,w)
    rng = np.random.default_rng(112)
    for n in range(4,10):
        for _ in range(3):
            gaps = rng.uniform(.15,1,n)
            errors.extend(check(gaps.cumsum(), rng.uniform(.3,2,n)))
    print(len(errors), "primal solves, max absolute mass or slope error", max(errors))
