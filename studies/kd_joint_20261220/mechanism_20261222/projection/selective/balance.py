"""Keep admissible teacher probability changes only in balanced pairs."""
import numpy as np


def best(u, low, high, w):
    """Maximize sum(w*u*x) by column with low <= 0 <= high and sum(w*x) = 0."""
    order = np.argsort(-u, axis=0)
    cap = w * (high - low)
    cum = np.take_along_axis(cap, order, axis=0).cumsum(axis=0)
    cut = (cum < -(w * low).sum(0)).sum(0).clip(max=len(u) - 1)
    col = np.arange(u.shape[1])
    price = u[order[cut, col], col]
    move = np.where(u > price, high, np.where(u < price, low, 0.0))
    # Equal prices carry only the amount needed for balance, proportionally.
    gap = -(w * move).sum(0)
    tied = (u == price) * np.where(gap > 0, high, -low)
    available = (w * tied).sum(0)
    share = np.divide(gap, available, out=np.zeros_like(gap), where=available > 0)
    move += tied * share.clip(-1, 1)
    assert abs((w * move).sum(0)).max() < 1e-10 * w.sum()
    return move


def selective(p2, ls, prob, y, g, weight, h, seed, include_free):
    u = prob[np.arange(len(y)), y, None] - prob
    return allocate(p2, ls, u, y, g, weight, h, seed, include_free)


def allocate(p2, ls, u, y, g, weight, h, seed, include_free):
    k = ls.shape[1]
    truth = np.eye(k)[y]
    d = (p2 - ls) * (1 - truth)
    rng = np.random.default_rng([20261223, h, seed])
    arms = ["Select", "Dose", "Shuffle"] + (["Free"] if include_free else [])
    delta = {a: np.zeros_like(ls) for a in arms}
    groups = np.split(np.argsort(g, kind="stable"), np.cumsum(np.bincount(g))[:-1])
    scaled = dose_guard = 0
    for ix in groups:
        w = weight[ix, None]
        score = u[ix]
        r = d[ix]
        move = best(score, r.clip(max=0), r.clip(min=0), w)

        # One group-wide factor preserves both signs and all column means.
        def reserve(x):
            peak = x.sum(1).max()
            return min(1.0, (ls[ix[0], y[ix[0]]] - 0.5000001) / peak) if peak > 0 else 1.0

        factor = reserve(move)
        scaled += factor < 1
        move *= factor
        delta["Select"][ix] = move
        amount = (w * abs(r)).sum(0)
        ratio = np.divide((w * abs(move)).sum(0), amount, out=np.zeros(k), where=amount > 0)
        delta["Dose"][ix] = r * ratio
        # Different per-column ratios can remove a compensating negative change in a row.
        dose = delta["Dose"][ix]
        if np.float32(ls[ix[0], y[ix[0]]] - dose.sum(1).max()) < 0.5:
            shared = reserve(dose)
            delta["Select"][ix] *= shared
            delta["Dose"][ix] *= shared
            dose_guard += 1
        shuffled = r[rng.permutation(len(r))]
        control = best(score, shuffled.clip(max=0), shuffled.clip(min=0), w)
        delta["Shuffle"][ix] = control * reserve(control)
        if include_free:
            budget = ls[ix] * (1 - truth[ix])
            delta["Free"][ix] = best(score, -budget, budget, w)

    def sums(a):
        return np.stack([np.bincount(g, weight * v) for v in a.T], axis=1)

    pick = delta["Select"]
    assert (pick * d >= 0).all() and (abs(pick) <= abs(d) + 1e-12).all()
    np.testing.assert_allclose(sums(abs(pick)), sums(abs(delta["Dose"])), rtol=0, atol=1e-10)
    value = lambda x: np.average((u * x).sum(1), weights=weight)
    size = lambda x: np.average(abs(x).sum(1), weights=weight)
    assert value(pick) >= -1e-10
    stats = dict(
        full=value(d),
        selected=value(pick),
        dose=value(delta["Dose"]),
        shuffled=value(delta["Shuffle"]),
        raw_mass=size(d),
        selected_mass=size(pick),
        shuffle_mass=size(delta["Shuffle"]),
        groups=len(groups),
        scaled=scaled,
        dose_guard=dose_guard,
        kept=(abs(pick) > 1e-10).sum() / np.count_nonzero(abs(d) > 1e-10),
    )
    out = {}
    error = 0.0
    for arm, v in delta.items():
        target = (ls + v - truth * v.sum(1, keepdims=True)).astype("float32")
        assert target.min() >= 0 and np.max(abs(target.sum(1, dtype=float) - 1)) < 1e-7
        assert (target[np.arange(len(y)), y] >= 0.5).all(), arm
        error = max(error, abs(sums(target - ls) / np.bincount(g, weight)[:, None]).max())
        out[arm] = target
    assert error < 1e-7
    return out, dict(**stats, mean_error=error)


def check():
    from scipy.optimize import linprog

    rng = np.random.default_rng(112)
    for n in [1, 5, 16]:
        w = rng.uniform(0.01, 2, (n, 1))
        u = rng.integers(-3, 4, (n, 4)).astype(float)
        r = rng.normal(size=u.shape)
        for lo, hi in [(r.clip(max=0), r.clip(min=0)), (-abs(r), abs(r))]:
            x = best(u, lo, hi, w)
            assert ((lo <= x) & (x <= hi)).all()
            for j in range(u.shape[1]):
                cost = -(w[:, 0] * u[:, j])
                ref = linprog(cost, A_eq=w.T, b_eq=[0.0], bounds=list(zip(lo[:, j], hi[:, j])))
                assert ref.success and abs(cost @ x[:, j] - ref.fun) < 1e-9
            assert not best(u * 0, lo, hi, w).any()
    # Only the first of these two candidate actions admits a beneficial transfer.
    ls = np.tile([0.92, 0.04, 0.04], (2, 1))
    t = ls + np.array([[-0.02, 0.01, 0.01], [0.04, -0.02, -0.02]])
    p = np.array([[0.65, 0.01, 0.34], [0.60, 0.36, 0.04]])
    y = np.zeros(2, dtype=int)
    q, diag = selective(t, ls, p, y, y, np.array([2.0, 1.0]), 0, 1, True)
    np.testing.assert_allclose(q["Select"], [[0.91, 0.05, 0.04], [0.94, 0.02, 0.04]], atol=1e-7)
    dz = q["Select"].astype(float) - ls
    derivative = ((p - np.eye(3)[y]) * dz).sum(1)
    np.testing.assert_allclose(np.average(derivative, weights=[2, 1]), -diag["selected"], atol=1e-7)
    # A near-limit row stays feasible in Select but loses its offset in the column-matched dose.
    ls = np.tile([0.92, 0.04, 0.04], (16, 1))
    t = ls.copy()
    t[:, 1] += np.r_[0.45, np.full(15, -0.03)]
    t[:, 2] += np.r_[np.full(6, -0.039), np.full(10, 0.0234)]
    t[:, 0] = 1 - t[:, 1:].sum(1)
    u = np.zeros_like(t)
    u[0, 1] = 1
    u[1:6, 2] = 1
    u[6:, 2] = 0.8
    y = np.zeros(16, dtype=int)
    q, diag = allocate(t, ls, u, y, y, np.ones(len(y)), 0, 1, True)
    assert diag["dose_guard"] == 1 and diag["scaled"] == 0
    assert q["Select"][0, 0] > q["Dose"][0, 0] >= 0.5
    print("LP, ties, unequal weights, derivative and matched dose guard passed.")


if __name__ == "__main__":
    check()
