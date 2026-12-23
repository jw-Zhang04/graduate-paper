"""Apply symmetric class-pair gates to projected non-target residuals."""
from itertools import combinations
import numpy as np
from scipy.linalg import hadamard


def edges(k):
    return list(combinations(range(k), 2))


def plan(k, key, seed):
    rng = np.random.default_rng([612234, key, seed])
    n = len(edges(k))
    d = hadamard(16)[:, rng.permutation(np.arange(1, 16))[:n]] * rng.choice([-1, 1], size=n)
    assert np.all(d.sum(0) == 0) and np.array_equal(d.T @ d, 16 * np.eye(n))
    return d


def mask(k, active):
    gate = np.zeros((k, k), dtype=bool)
    a, b = np.triu_indices(k, 1)
    gate[a, b] = active
    return gate | gate.T


def apply(p, ls, group, y, w, active, controls=False):
    k = p.shape[1]
    gate = mask(k, active)
    ii = np.arange(len(y)), y
    residual = p - ls
    d = residual * gate[y]
    d[ii] = -d.sum(1)

    def energy(v):
        return np.bincount(group, w * (v * v).sum(1))

    full, part = energy(residual), energy(d)
    # One multiplier for the entire group preserves the mean of each column.
    bound = np.ones(len(full))
    np.minimum.at(bound, group, (ls[ii] - 0.5) / np.maximum(-d[ii], 1e-30))
    scale = np.minimum(bound, np.sqrt(np.divide(full, part, out=np.ones_like(part), where=part > 0)))
    delta = d * scale[group, None]
    out = {"Rel": ls + delta}
    if controls:
        kept = energy(delta)
        dose = np.sqrt(np.divide(kept, full, out=np.zeros_like(full), where=full > 0))
        assert dose.max() < 1 + 1e-9
        out["Dose"] = ls + residual * dose[group, None]
        # Same true probability, per-row energy and group means, shifted action names.
        cycle = np.tile(np.arange(k), (k, 1))
        for c in range(k):
            r = np.flatnonzero(np.arange(k) != c)
            cycle[c, r] = np.roll(r, 1)
        out["Rotate"] = np.take_along_axis(out["Rel"], cycle[y], axis=1)
        np.testing.assert_array_equal(out["Rotate"][ii], out["Rel"][ii])
        for name in ["Dose", "Rotate"]:
            np.testing.assert_allclose(energy(out[name] - ls), kept, atol=1e-12, rtol=1e-9)
    err = 0.0
    for a, q in out.items():
        out[a] = stored = q.astype("float32")
        assert (
            stored.min() > 0 and stored[ii].min() >= 0.5 and abs(stored.sum(1, dtype=float) - 1).max() < 2e-7
        )
        for j in range(k):
            err = max(
                err, abs(np.bincount(group, w * (stored[:, j] - ls[:, j])) / np.bincount(group, w)).max()
            )
    assert err < 1e-7
    stats = dict(
        mean_error=err,
        retained=energy(delta).sum() / full.sum(),
        min_scale=scale.min(),
        limited=int((scale < 1 - 1e-9).sum()),
        active=int(sum(active)),
    )
    return out, stats
