"""Tests of the conditional loss and the cone using training targets only."""
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import minimize, brentq
from scipy.special import expit

from check_cloud import ROOT, ZIP, arrays, SEEDS

sys.path.insert(0, str(ROOT / "mechanism_20261222/projection/joint"))
from joint import joint


def quadratic_tests():
    rng = np.random.default_rng(261227)
    rows = []
    for t in range(48):
        w = rng.uniform(0.1, 1, 9)
        w = (w / w.sum()).reshape(3, 3)
        z = rng.normal(size=(9, 4))
        if t % 8 == 0:
            z[1] = z[0]
        y = np.arange(9) // 3
        # The archive perturbs the logits for an extra test at the end of each trial.
        rng.normal(size=(3, 4))
        d = z - z[np.arange(9), y, None]
        v = d[np.arange(4) != y[:, None]].reshape(3, 3, 3)
        W = w.sum(1)
        p = w / W[:, None]
        v -= (v * p[:, :, None]).sum(1, keepdims=True)
        order = np.argsort(v, axis=1)[:, ::-1, :]
        u = np.take_along_axis(v, order, axis=1)
        a = np.take_along_axis(p[:, :, None], order, axis=1)
        top = np.cumsum(u * a, axis=1)
        mass = np.cumsum(a, axis=1)

        # The threshold equals the max over weighted candidate prefixes.
        def theta(b):
            return ((top - b) / mass).max(1)

        b = brentq(lambda t: W @ theta(t).sum(1), 0, 10, xtol=1.0e-14)
        est = np.maximum(v - theta(b)[:, None, :], 0)
        dw = np.repeat(w.ravel(), 3)

        def obj(z):
            return (dw @ (z - v.ravel()) ** 2) / 2

        def jac(z):
            return dw * (z - v.ravel())

        def fun(z):
            return np.diff((p[:, :, None] * z.reshape(3, 3, 3)).sum(1).reshape(-1))

        constraint = dict(type="eq", fun=fun, jac=lambda z: np.array([fun(r) for r in np.eye(27)]).T)
        result = minimize(
            obj,
            np.full(27, 0.2),
            method="SLSQP",
            jac=jac,
            bounds=[(0, None)] * 27,
            constraints=constraint,
            options={"ftol": 1e-13, "maxiter": 400},
        )
        assert result.success
        rows.append(
            (abs(obj(est.ravel()) - result.fun), max(abs(est.ravel() - result.x)), abs(fun(est)).max())
        )
    worst = np.max(rows, 0)
    print("48 cone QPs: objective, coordinate, equality errors", worst)
    assert worst[0] < 1e-9 and worst[1] < 3e-5 and worst[2] < 1e-10


def pair_signal(q3, q6, g, w):
    a, b = np.triu_indices(q6.shape[1], 1)
    groups = g.reshape(-1, 96)
    batch, l, r = np.nonzero(np.triu(groups[:, :, None] == groups[:, None, :], k=1))
    i, j = 96 * batch + l, 96 * batch + r
    group = g + np.arange(len(g)) // 96 * (g.max() + 1)
    weight = w[i] * w[j] / np.bincount(group, w)[group[i]]
    np.testing.assert_allclose(w[i], w[j], atol=1e-14, rtol=0)

    def gradient(q):
        delta = np.log(q[i]) - np.log(q[j])
        z = (expit(delta[:, a] - delta[:, b]) - 0.5) * weight[:, None]
        edge = z @ (np.eye(6)[a] - np.eye(6)[b])
        # Constant factor and overall sign cancel in the comparison.
        res = np.zeros_like(q, dtype=float)
        np.add.at(res, i, edge)
        np.add.at(res, j, -edge)
        for v in res.T:
            np.testing.assert_allclose(np.bincount(group, v), 0, atol=1e-12)
        return res

    v3, v6 = gradient(q3), gradient(q6)
    dot = lambda u, v: (u * v).sum()
    mag = lambda u: np.sqrt(dot(u, u))
    cos = dot(v3, v6) / mag(v3) / mag(v6)
    return cos, mag(v6) / mag(v3), mag(v6 - v3) / mag(v6)


def examine(archive, tag):
    with arrays(archive, "teachers/" + tag) as meta, arrays(archive, "results/targets/" + tag) as data:
        q = meta["q6"].astype(float)
        q /= q.sum(1, keepdims=True)
        y, u, w = meta["y"], meta["person"], meta["w"]
        cone, p2 = data["cone"].astype(float), data["p2"].astype(float)
        q3 = meta["q3"].astype(float)
    one = np.eye(6)[y]
    assert abs(w.sum() - 1) < 1e-8 and cone.min() >= 0 and abs(cone.sum(1) - 1).max() < 1e-6
    frame = pd.DataFrame(dict(person=u, y=y))
    g = frame.groupby(["person", "y"]).ngroup().to_numpy()
    W = np.bincount(g, w)

    def mean(x):
        return np.stack([np.bincount(g, w * c) for c in x.T], axis=1) / W[:, None]

    def center(x):
        return x - mean(x)[g]

    def dot(a, b):
        return (w[:, None] * a * b).sum()

    lr = np.log(q)
    v = center(lr - lr[np.arange(len(y)), y, None])
    # Recover the unscaled projection from <v,A> = <A,A>.
    raw = cone * (1 - one)
    multiplier = dot(v, raw) / dot(raw, raw)
    A = raw * multiplier
    b = (w @ A.sum(1)) / 5
    active = A > 0
    theta = mean((v - A) * active) / np.maximum(1e-20, mean(active))
    err = max(
        abs(mean(A) - b * (1 - mean(one))).max(),
        abs(A - np.maximum(v - theta[g], 0) * (1 - one)).max(),
        abs(W @ theta.sum(1)),
    )
    peak = A.sum(1).max()
    assert err < 3e-6 and abs(peak - multiplier / 2) < 2e-6 and peak > 5

    def cosine(c):
        return dot(v, c) / np.sqrt(dot(v, v) * dot(c, c))

    assert cosine(A) >= cosine(p2 * (1 - one))
    J = joint(q, frame, w, 0.1 * (1 - 1 / 6) / 0.5)
    delta = np.log(J / q)
    j_err = abs(center(delta - delta[:, [0]])).max()
    assert j_err < 1e-9
    groups = g.reshape(600, 96)
    count = np.array([np.bincount(x, minlength=len(W)) for x in groups])
    size = count[np.arange(600)[:, None], groups].ravel()
    return (
        err,
        j_err,
        6 * b / multiplier,
        cosine(A),
        cosine(p2 * (1 - one)),
        w @ (size > 1),
        w @ (1 - 1 / size),
        *pair_signal(q3, q, g, w),
    )


if __name__ == "__main__":
    quadratic_tests()
    with ZipFile(ZIP) as archive:
        rows = [
            (ds, *examine(archive, f"{ds}_{s}_{h}"))
            for ds in ("UCI", "MOT")
            for h in range(4)
            for s in SEEDS
        ]
    t = pd.DataFrame(
        rows, columns="ds KKT J_error eps cosine P2_cos cover trace cos63 norm63 diff63".split()
    )
    print(t[["KKT", "J_error"]].max(), t.groupby("ds").mean().to_string(), sep="\n")
