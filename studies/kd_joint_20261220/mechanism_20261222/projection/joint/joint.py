"""Full KL projection. All inputs are training projections, never held-out scores."""
import numpy as np
from scipy.special import rel_entr, logit


def joint(e, frame, w, budget):
    """budget is the group mean off-target mass before hard-label mixing."""
    n, k = e.shape
    assert e.min() > 0 and w.min() > 0 and 0 < budget < 1
    q = np.empty_like(e, dtype=float)
    for (_, y), ix in frame.groupby(["person", "y"]).indices.items():
        a = w[ix] / w[ix].sum()
        goal = np.full(k, budget / (k - 1))
        goal[y] = 1 - budget
        r = e[ix].astype(float)
        for _ in range(2000):
            r *= goal / (a @ r)
            r /= r.sum(1, keepdims=True)
            if np.max(abs(a @ r - goal)) < 1e-12:
                break
        else:
            raise ArithmeticError("Joint projection failed to match column means")
        q[ix] = r
    return q


def compare(e, frame, w, target, ls, lam):
    """The reference target is the existing P2 after hard-label mixing."""
    y = frame.y.to_numpy()
    n, k = e.shape
    ix = np.arange(n), y
    one = np.eye(k)[y]
    goal = (ls - (1 - lam) * one) / lam
    budget = 1 - goal[0, y[0]]
    e = e.astype(float)
    e /= e.sum(axis=1, keepdims=True)
    p = (target - (1 - lam) * one) / lam
    j = joint(e, frame, w, budget)
    full = (1 - lam) * one + lam * j
    flat = full[ix][:, None] * one + (1 - full[ix][:, None]) * (1 - one) / (k - 1)
    targets = {"J": full.astype("float32"), "JC": flat.astype("float32")}
    group = frame.groupby(["person", "y"]).ngroup().to_numpy()
    mass = np.bincount(group, w)

    def avg(x):
        return np.average(x, weights=w)

    def grouped(x):
        return np.bincount(group, w * x) / mass

    def center(x):
        return x - grouped(x)[group]

    def kl(a, b):
        return avg(rel_entr(a, b).sum(1))

    def binary(q):
        return np.column_stack((q[ix], 1 - q[ix]))

    err = 0.
    for q in [*targets.values(), target.astype("float32")]:
        assert q.min() > 0 and q[ix].min() >= 0.5
        np.testing.assert_allclose(q.sum(1, dtype=float), 1, atol=2e-7, rtol=0)
        err = max(err, *(abs(grouped(v)).max() for v in (q - ls).T))
    assert err < 1e-7
    np.testing.assert_array_equal(targets["J"][ix], targets["JC"][ix])
    # J retains all class-pair log odds contrasts. P2 retains the binary contrast.
    log_ratio = np.log(j / e)
    full_err = max(abs(center(v)).max() for v in (log_ratio - log_ratio[:, :1]).T)
    bin_err = abs(center(logit(p[ix]) - logit(e[ix]))).max()
    assert max(bin_err, full_err) < 1e-7
    cost_p, cost_j, gap = kl(p, e), kl(j, e), kl(p, j)
    a_p, a_j, shift = kl(binary(p), binary(e)), kl(binary(j), binary(e)), kl(binary(j), binary(p))
    residual = max(abs(cost_p - cost_j - gap), abs(a_j - a_p - shift))
    assert residual < 1e-8
    change = abs(target[ix] - full[ix])
    stats = dict(rows=n, groups=len(mass), mean_error=err, joint_odds_error=full_err,
                 p2_binary_error=bin_err, identity_error=residual, kl_p2=cost_p, kl_j=cost_j,
                 extra_kl=gap, binary_p2=a_p, binary_j=a_j, binary_extra=shift,
                 true_mae=100 * avg(change), true_gt1=100 * avg(change > .01),
                 rms_to_ls=np.sqrt(avg(((target - ls) ** 2).sum(1))))
    return targets, stats
