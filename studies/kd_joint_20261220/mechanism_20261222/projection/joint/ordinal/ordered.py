"""Information projection with a weak ordering of the binary off-target mass."""
import numpy as np
from scipy.optimize import root
from scipy.special import expit, logit, rel_entr
from sklearn.isotonic import isotonic_regression

from joint import joint


def ordered_group(e, y, a, b, j):
    """a sums to one. The true class anchors the column multipliers."""
    cols = np.arange(e.shape[1]) != y
    order = np.argsort(-e[:, y], kind="stable")
    a, e, j = a[order], e[order], j[order]
    m = 1 - e[:, y]
    log_odds = -logit(e[:, y])
    r = e[:, cols] / m[:, None]
    # Equal original masses must stay equal, even for different rivals.
    start = np.r_[0, 1 + np.flatnonzero(np.diff(m))]
    weight = np.add.reduceat(a, start)
    group = np.cumsum(np.r_[False, np.diff(m) != 0])
    goal = b / r.shape[1]

    def evaluate(d, out=False):
        tilted = r * np.exp(d - d.max())
        z = tilted.sum(1)
        v = tilted / z[:, None]
        raw = log_odds + np.log(z) + d.max()
        grouped = np.add.reduceat(a * raw, start) / weight
        fitted = isotonic_regression(grouped, sample_weight=weight)[group]
        s = expit(fitted)
        if out:
            q = np.empty_like(e)
            q[order, y] = 1 - s
            q[np.ix_(order, cols)] = s[:, None] * v
            # KKT conditions for every cumulative inequality, checked at tie boundaries.
            cs = np.cumsum(weight * (grouped - fitted[start]))
            assert cs.min() >= -1e-9 and abs(cs[-1]) < 1e-9
            assert np.all(np.diff(fitted) >= 0)
            assert np.max(abs(cs[:-1] * np.diff(fitted[start])), initial=0) < 1e-9
            return q
        x = a * s
        u = x @ v
        blocks = np.r_[0, 1 + np.flatnonzero(np.diff(fitted))]
        block_w = np.add.reduceat(a, blocks)
        mean = np.add.reduceat(a[:, None] * v, blocks, axis=0) / block_w[:, None]
        curvature = block_w * s[blocks] * (1 - s[blocks])
        jac = np.diag(u) - v.T @ (x[:, None] * v) + mean.T @ (curvature[:, None] * mean)
        return u - goal, jac

    ratio = np.log(j[0] / e[0])
    initial = ratio[cols] - ratio[y]
    sol = root(evaluate, initial, jac=True, options={"xtol": 1e-10})
    q = evaluate(sol.x, out=True)
    assert abs(a @ q[order][:, cols] - goal).max() < 1e-9, sol.message
    return q


def projected_order(e, frame, w, p2, ls, lam):
    e = e.astype(float)
    e /= e.sum(1, keepdims=True)
    y = frame.y.to_numpy()
    one = np.eye(e.shape[1])[y]
    b = (1 - ls[0, y[0]]) / lam
    j = joint(e, frame, w, b)
    p = (p2 - (1 - lam) * one) / lam
    q = np.empty_like(e)
    total = bad = error = 0.
    groups = frame.groupby(["person", "y"]).indices
    violated = 0
    for (_, label), ix in groups.items():
        a = w[ix] / w[ix].sum()
        z = ordered_group(e[ix], label, a, b, j[ix])
        q[ix] = z
        stored = ((1 - lam) * one[ix] + lam * z).astype("float32")
        error = max(error, np.max(abs(a @ stored - ls[ix[0]])))
        # Compare true probabilities: both rankings reverse when using off-target mass.
        t, u = e[ix, label], j[ix, label]
        up = t[:, None] > t[None, :] + 1e-10
        inv = up & (u[:, None] < u[None, :] - 1e-10)
        mass = w[ix].sum()
        total += mass * (a @ (up @ a))
        bad += mass * (a @ (inv @ a))
        idx = np.argsort(t)
        tied = (np.diff(t[idx]) == 0) & (abs(np.diff(u[idx])) > 1e-10)
        violated += int(inv.any() or tied.any())
    assert error < 1e-7 and q.min() > 0
    np.testing.assert_allclose(q.sum(1), 1, rtol=0, atol=1e-12)
    target = (1 - lam) * one + lam * q
    assert np.min(target[np.arange(len(y)), y]) > .5

    def kl(x, r):
        return np.average(rel_entr(x, r).sum(1), weights=w)

    cj, co, cp = kl(j,e), kl(q,e), kl(p,e)
    assert cj <= co + 1e-9 and co <= cp + 1e-9
    assert abs(co - cj - kl(q, j)) < 1e-8 and cp - co >= kl(p, q) - 1e-8
    stats = dict(rows=len(e), groups=len(groups), mean_error=error, groups_violated=violated,
                 reversed_pairs=bad / w.sum(), distinct_pairs=total / w.sum(),
                 kl_p2=cp, kl_o=co, kl_j=cj, order_cost=co-cj, spacing_cost=cp-co,
                 rms_to_ls=np.sqrt(np.average(((p2-ls)**2).sum(1),weights=w)))
    return {"O": target.astype("float32")}, stats
