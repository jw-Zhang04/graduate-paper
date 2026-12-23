"""Small independent primal solves, including a reversal, ties, and non-uniform weights."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import rel_entr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "ordinal"), str(HERE.parent)]
from joint import joint
from ordered import ordered_group
from targets import projected, teacher_parts, SOFT, SMOOTH


def check(e, a):
    n, k = e.shape
    a = np.asarray(a, dtype=float) / np.sum(a)
    f = pd.DataFrame(dict(person=0, y=np.zeros(n, dtype=int)))
    target, _, _, _ = projected(teacher_parts(e, f), f, a)
    p2 = (target - (1-SOFT) * np.eye(k)[f.y]) / SOFT
    b = SMOOTH * (k - 1) / k / SOFT
    j = joint(e, f, a, b)
    o = ordered_group(e, 0, a, b, j)
    order = np.argsort(-e[:,0])
    tie = np.diff(e[order, 0]) == 0

    def unpack(x):
        v = x.reshape(n, k-1)
        return np.column_stack((1-v.sum(1), v))

    def cost(x):
        return (a @ rel_entr(unpack(x), e)).sum()

    def steps(x):
        return -np.diff(unpack(x)[order, 0])

    # Independent solver in n*(k-1) coordinates. Drop one redundant total for P2.
    for method, actual in [("J", j), ("O", o), ("P2", p2)]:
        constraints = [dict(type="eq", fun=lambda x: a @ unpack(x)[:,1:] - b/(k-1)),
                       dict(type="ineq", fun=lambda x: unpack(x)[:,0]-1e-10)]
        if method == "O":
            if tie.any():
                constraints.append(dict(type="eq", fun=lambda x: steps(x)[tie]))
            if (~tie).any():
                constraints.append(dict(type="ineq", fun=lambda x: steps(x)[~tie]))
        if method == "P2" and n > 1:
            constraints.append(dict(type="eq", fun=lambda x: unpack(x)[:-1,0] - p2[:-1,0]))
        init = np.full(n*(k-1), b/(k-1))
        res = minimize(cost, init, method="SLSQP", bounds=[(1e-10,1.)]*len(init),
                       constraints=constraints, options=dict(ftol=1e-13, maxiter=500))
        assert res.success, res.message
        np.testing.assert_allclose(actual, unpack(res.x), atol=2e-6, rtol=0)
    return j, o, p2


if __name__ == "__main__":
    j, o, p = check(np.array([[.60,.39,.01], [.61,.20,.19]]), [1,1])
    assert j[0,0] > j[1,0] and o[0,0] == o[1,0] and p[0,0] < p[1,0]
    check(np.array([[.6,.39,.01],[.6,.2,.2],[.8,.14,.06],[.24,.51,.25]]), [2,1,4,3])
    # Equal rival proportions imply equivalence even at different original confidence.
    for e in (np.array([[.4,.45,.15],[.8,.15,.05]]), np.array([[.8,.15,.05]])):
        j, o, p = check(e, np.arange(1,len(e)+1))
        np.testing.assert_allclose(j, p, atol=1e-9, rtol=0)
        np.testing.assert_allclose(o, p, atol=1e-9, rtol=0)
    print("Primal KL checks passed for J, O and P2.")
