"""Only the new objectives. Use the existing four-dataset solver, augmentation and loss weights."""
import numpy as np
from scipy.optimize import brentq

import reference
from common import tc, torch, teacher_parts
from targets import balance_mass, balance_rivals
from torch.nn import functional as F

GRID = {
    "LS10": (1,),
    "Low": (0.10, 0.05, 0.025),
    "Temp1": (0.25, 0.1, 0.5),
    "Shared": (0.5, 0.25, 0.1),
    "Cone": (1,),
    "Pair": (0.25, 0.1, 0.5),
    "Zero": (0.25, 0.1, 0.5),
}
CONFIG = {f"{a}_{j}": (a, v) for a, grid in GRID.items() for j, v in enumerate(grid)}
GROUP = ["person", "y"]


def shared(parts, frame, w, lam):
    one, rivals, odds = parts
    k = one.shape[1]
    y = frame.y.to_numpy()
    group = frame.groupby(GROUP).ngroup().to_numpy()
    size = np.bincount(group, w)
    budget = 0.1 * (1 - 1 / k)
    mass = balance_mass(odds, group, w, budget / lam)[:, None]
    base = one * (1 - mass) + mass * rivals
    pool = tc.total(mass * rivals, y, w)
    rho = pool / pool.sum(1, keepdims=True)
    factor = (w * np.bincount(group)[group] / size[group])[:, None]
    v = tc.project(base * factor, rho[y], frame) / factor
    out = (1 - lam) * one + lam * v
    np.testing.assert_allclose(out[one > 0], (1 - lam * mass).ravel(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(tc.total(out * (1 - one), y, w), lam * pool, atol=1e-8)
    stored = out.astype("float32")
    residual = tc.total(stored - (1 - budget) * one - budget * rho[y], group, w)
    err = abs(residual / size[:, None]).max()
    assert err < 1e-7 and stored.min() > 0
    return stored, err


def cone(q, frame, w):
    """Weighted projection onto nonnegative arrays with one common group-column mean."""
    y = frame.y.to_numpy()
    n, k = q.shape
    g = frame.groupby(GROUP).ngroup().to_numpy()
    w = w / w.sum()
    W = np.bincount(g, w)
    one = np.eye(k)[y]
    other = one == 0
    logp = np.log(q.astype(float))
    x = (logp - logp[np.arange(n), y, None])[other].reshape(n, k - 1)
    v = x - (tc.total(x, g, w) / W[:, None])[g]
    if abs(v).max() < 1e-12:
        return one.astype("float32"), 0.0, 0.0
    # For fixed b, the active prefix maximizes (sum(weight*v)-b)/sum(weight).
    prefix = []
    for idx in frame.groupby(GROUP).indices.values():
        order = idx[np.argsort(-v[idx], axis=0)]
        weights = w[order] / W[g[idx[0]]]
        vals = np.take_along_axis(v, order, axis=0)
        prefix.append((np.cumsum(weights * vals, axis=0), np.cumsum(weights, axis=0)))
    starts = np.r_[0, np.bincount(g).cumsum()[:-1]]
    weighted, mass = map(np.concatenate, zip(*prefix))

    def threshold(b):
        return np.maximum.reduceat((weighted - b) / mass, starts, axis=0)

    b = brentq(lambda b: W @ threshold(b).sum(1), 0, v.max() + 1, xtol=1e-14)
    theta = threshold(b)
    a = np.maximum(v - theta[g], 0)
    err = max(
        abs(tc.total(a, g, w) / W[:, None] - b).max(),
        abs(W @ theta.sum(1)),
        abs(w @ ((v - a) * a).sum(1)),
    )
    scale = 0.5 / a.sum(1).max()
    result = one * (1 - scale * a.sum(1, keepdims=True))
    result[other] = (scale * a).ravel()
    assert err < 1e-7 and result.min() >= 0 and result[~other].min() >= 0.5 - 1e-12
    budget = scale * b * (k - 1)
    np.testing.assert_allclose(w @ (result * (1 - one)).sum(1), budget, atol=1e-9)
    return result.astype("float32"), budget, err


def p2_at_budget(parts, frame, w, budget):
    one, rivals, odds = parts
    if not budget:
        return one.astype("float32")
    g = frame.groupby(GROUP).ngroup().to_numpy()
    mass = balance_mass(odds, g, w, 2 * budget)[:, None]
    out = 0.5 * (one + balance_rivals(one * (1 - mass) + rivals * mass, frame, w))
    goal = (1 - budget) * one + (1 - one) * budget / (one.shape[1] - 1)
    assert abs(tc.total(out - goal, g, w) / np.bincount(g, w)[:, None]).max() < 1e-7
    return out.astype("float32")


def kd_loss(lam):
    def loss(tag, z, i, y, w, q):
        weight = w[i] / w[i].sum()
        ce = (weight * F.cross_entropy(z, y[i], reduction="none")).sum()
        kd = -(q[tag][i] * F.log_softmax(z / 2, dim=1)).sum(1)
        return (1 - lam) * ce + 4 * lam * (weight * kd).sum(), None

    return loss


def edge_data(frame, w, k, batch_size=96):
    """Padded incidence matrices keep the autograd graph static across batches."""
    g = frame.groupby(GROUP).ngroup().to_numpy().reshape(-1, batch_size)
    weights = w.reshape(g.shape)
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-7, rtol=0)
    batch, a, b = np.nonzero(np.triu(g[:, :, None] == g[:, None, :], k=1))
    count = np.bincount(batch, minlength=len(g))
    pos = np.arange(len(batch)) - (count.cumsum() - count)[batch]
    inc = np.zeros((len(g), max(1, count.max()), batch_size), dtype="float32")
    edge_w = np.zeros(inc.shape[:2], dtype="float32")
    inc[batch, pos, a] = 1
    inc[batch, pos, b] = -1
    group = g + np.arange(len(g))[:, None] * (g.max() + 1)
    W = np.bincount(group.ravel(), weights.ravel())
    edge_w[batch, pos] = weights[batch, a] * weights[batch, b] / W[group[batch, a]]
    i, j = np.triu_indices(k, 1)
    dif = (np.eye(k)[i] - np.eye(k)[j]).T.copy().astype("float32")
    cover = np.bincount(group.ravel())[group] > 1
    stats = (float(weights[cover].sum() / len(g)), float(2 * edge_w.sum(dtype=float) / len(g)))
    return (inc, edge_w, dif), stats


def pair_loss(edges, lam):
    # test_grad() uses the first batch on CPU, while solve() captures the same operation on GPU.
    matrices = {}

    def loss(tag, z, i, y, w, q):
        if z.device not in matrices:
            matrices[z.device] = tuple(torch.as_tensor(x, device=z.device, dtype=z.dtype) for x in edges)
        inc, edge_w, dif = matrices[z.device]
        step = torch.div(i[:1], len(i), rounding_mode="floor")
        h = edge_w.index_select(0, step)[0]
        A = inc.index_select(0, step)[0]
        # q contains log teacher probabilities at T=2, or zeros for the no-teacher control.
        u = torch.sigmoid((A @ q[tag][i]) @ dif)
        d = ((A @ z) @ dif) / 2
        soft = (h * F.binary_cross_entropy_with_logits(d, u, reduction="none").mean(1)).sum()
        hard = (w[i] * F.cross_entropy(z, y[i], reduction="none")).sum() / w[i].sum()
        k = z.shape[1]
        return (1 - lam) * hard + lam * (8 * (k - 1) / k) * soft, None

    return loss
