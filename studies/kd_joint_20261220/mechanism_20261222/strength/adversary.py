"""Choose a whole-person permutation under two sets of training weights."""
from .support import maximize, np, prob, total
from allocation import balanced

NAMES = ("reverse_H", "reverse_K", "reverse_L",
         "batch_reverse_H", "batch_reverse_K", "batch_reverse_L")


def contrast_target(t, g, w, labels, h, seed):
    """Use only the original training order and labels from allocation.allocate."""
    p, v = labels["P"], labels["V"]
    who = t.groupby("person").fold.first()
    u = np.searchsorted(who.index, t.person)
    n = len(who)
    b = total(v.astype(float)-p,g,w).reshape(n,-1)
    energy = 2 * (b*b).sum()
    info = dict(status=None, optimal=False, upper_bound=None, mip_gap=None,
                people=" ".join(map(str,who.index)), donor="", draw="", moved=0, column_error=None,
                distance=0., main=False, **dict.fromkeys(NAMES))
    if energy == 0:
        return None, info
    m = len([a for a in labels if a.startswith("R")])
    maps = np.empty((m, n), int)
    for fold, block in who.groupby(who).indices.items():
        assert fold != h and len(block) == m
        maps[:,block] = block[balanced(m,m,h,fold,seed)]

    _, window, counts = np.unique(t.id, return_inverse=True, return_counts=True)
    # Undo appearance averaging to recover each window's weight in the optimizer.
    batches = (w * counts[window]).reshape(-1,96)
    batch = (batches / batches.sum(1,keepdims=True)).ravel() / len(batches)
    weights = np.stack([w / w.sum(),batch])
    base = prob(p)
    logp = np.log(base)

    def features(q):
        z = prob(q)
        logz = np.log(z)
        return np.stack([-(z*logz).sum(1), (z*(logp-logz)).sum(1), ((z-base)**2).sum(1)])

    ref = features(v)
    edges = np.empty((6,m,n))
    for j in range(m):
        q = labels[f"R{j}"]
        delta = features(q) - ref
        edges[:,j] = [np.bincount(u, wt*a) for wt in weights for a in delta]
    np.testing.assert_allclose(edges[:,maps == np.arange(n)], 0, atol=1e-12, rtol=0)

    distance = ((b[maps]-b)**2).sum(2) / energy
    ii = np.tile(np.arange(n),m)
    constraints = edges.reshape(6,-1) * np.array([1e5,1e5,1e6]*2)[:,None]
    sol = maximize(ii,maps.ravel(),distance.ravel(),constraints,time_limit=15.)
    info.update(status=int(sol.status), optimal=bool(sol.success))
    if sol.mip_dual_bound is not None and np.isfinite(sol.mip_dual_bound):
        info["upper_bound"] = float(-sol.mip_dual_bound)
    if sol.mip_gap is not None and np.isfinite(sol.mip_gap):
        info["mip_gap"] = float(sol.mip_gap)
    if sol.x is None:
        return None, info

    chosen = sol.x.reshape(m,n) > .5
    assert (chosen.sum(0) == 1).all()
    draw = chosen.argmax(0)
    donor = maps[draw,np.arange(n)]
    np.testing.assert_array_equal(np.sort(donor), np.arange(n))
    rows = draw[u]
    qstar = np.empty_like(v)
    for j in np.unique(draw):
        mask = rows == j
        qstar[mask] = labels[f"R{j}"][mask]
    assert qstar.dtype == np.float32 and qstar.min() > 0
    np.testing.assert_array_equal(qstar[np.arange(len(t)),t.y], v[np.arange(len(t)),t.y])
    err = abs(total(qstar.astype(float)-p,g,w).reshape(n,-1)-b[donor]).max()
    assert err < 3e-7
    achieved = (weights @ (features(qstar) - ref).T).ravel()
    np.testing.assert_allclose(achieved,edges[:,chosen].sum(1),atol=1e-11,rtol=0)
    assert achieved.min() >= -1e-10
    d = float(distance[chosen].sum())
    moved = int((donor != np.arange(n)).sum())
    info.update(donor=" ".join(map(str,who.index[donor])), draw=" ".join(map(str,draw)),
                distance=d, moved=moved, main=bool(d >= .25 and moved >= 4), column_error=float(err),
                **dict(zip(NAMES, map(float,achieved))))
    return qstar if moved else None, info
