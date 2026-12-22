"""Whole-person reassignment at fixed first and second moments of U-G."""
from pathlib import Path
from math import lcm
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULT = HERE / "results"
DEEP = ROOT / "stairs_control/results/selection"
sys.path.insert(0, str(ROOT / "selection"))
from run_selection import ce, pd, np, torch, teacher_dir, FOLDS, steps, inputs, verify_ledger, scores
from replay import targets

SEEDS = ce.SEEDS
PANELS = {"KU": "KU", "MOT": "MOT", "WISDM": "WISDM", "deep": "WISDM"}


def source(panel, t, h):
    if panel == "deep":
        with np.load(DEEP / f"targets{h}.npz") as f:
            np.testing.assert_array_equal(f["person"], t.person)
            np.testing.assert_array_equal(f["y"], t.y)
            return {a: f[a] for a in ("G", "U", "E")}
    with np.load(teacher_dir(panel) / "targets.npz") as f:
        q = targets(t, f[f"E{h}"], f[f"H{h}"])
    return {a: q[a] for a in ("G", "U", "E")}


def balanced(m, draws, h, v, seed):
    rng = np.random.default_rng([20261222, h, v, seed])
    # Each recipient receives every donor equally often, including itself.
    pos = (rng.permutation(m)[:, None] + rng.permutation(m)) % m
    rows = rng.permutation(m)[pos]
    out = np.tile(rows, (draws // m, 1))[rng.permutation(draws)]
    assert np.array_equal(np.sort(out, 0), np.repeat(np.arange(m), draws // m)[:, None] + np.zeros(m, int))
    assert (np.sort(out, 1) == np.arange(m)).all()
    return out


def orbit(X, b, a, g, maps):
    n = b / np.sqrt(a)
    n /= np.linalg.norm(n)
    e = np.ones_like(n) / np.sqrt(len(n))
    skew = np.outer(e, n) - np.outer(n, e)
    A = np.eye(len(n)) + skew + skew @ skew / (1 + e @ n)
    np.testing.assert_allclose(A @ n, e, atol=1e-12)
    np.testing.assert_allclose(A.T @ A, np.eye(len(n)), atol=1e-12)
    # All permutations share this scale. Opposite order minimizes each scalar product.
    Z = A @ X
    minimum = np.sort(A.T, 1) @ np.sort(Z, 0)[::-1]
    lower = np.sqrt(a)[:, None] * g
    scale = min(1.0, 0.99 / np.max(-minimum / lower))
    Y = A.T @ Z[maps]
    assert np.all(Y >= minimum - 1e-12)
    assert np.max(abs(Y.mean(0))) < 1e-12
    # Necessary bound for any zero-mean random assignment with these row constraints.
    upper = (n @ lower)[None, :] / n[:, None] - lower
    bound = (lower * upper).sum(0)
    return scale, Y, (X * X).sum(0), bound


def assign(t, q, h, seed):
    assert (t.fold != h).all() and t.index.equals(pd.RangeIndex(len(t)))
    counts = t.groupby("fold").person.nunique()
    draws = lcm(*counts)
    g0, u0 = q["G"], q["U"]
    y = t.y.to_numpy()
    k = g0.shape[1]
    R = np.stack([g0] * (draws + 1))
    weights = ce.weights(t.person.to_numpy(), y, k)
    rows, ledgers = [], []
    for v, fold in t.groupby("fold"):
        people = np.sort(fold.person.unique())
        maps = balanced(len(people), draws, h, v, seed)
        for draw, donor in enumerate(maps):
            ledgers.append([v, draw, " ".join(map(str, people)), " ".join(map(str, people[donor]))])
        assert fold.y.nunique() == k
        for label, part in fold.groupby("y"):
            idx = part.index.to_numpy()
            u = np.searchsorted(people, part.person.to_numpy())
            assert len(np.unique(u)) == len(people)
            other = np.flatnonzero(np.arange(k) != label)
            E = q["E"][idx].astype(float)
            w = weights[idx]
            r = 1 - E[:, label]
            a = np.bincount(u, weights=w * r * r)
            b = np.bincount(u, weights=w * r)
            p = np.zeros((len(people), k - 1))
            np.add.at(p, u, E[:, other] * w[:, None])
            g = p.sum(0) / p.sum()
            p /= p.sum(1, keepdims=True)
            c = p - g
            np.testing.assert_allclose(b @ c, 0, atol=2e-7)
            c -= np.average(c, axis=0, weights=b)
            base = r[:, None] * g
            np.testing.assert_allclose(base, g0[idx][:, other], atol=1e-7, rtol=0)
            np.testing.assert_allclose(base + r[:, None] * c[u], u0[idx][:, other], atol=1e-7, rtol=0)
            X = np.sqrt(a)[:, None] * c
            scale, Y, energy, bound = orbit(X, b, a, g, maps)
            all_x = np.concatenate([X[None], Y])
            vectors = scale * all_x / np.sqrt(a)[None, :, None]
            vals = r[None, :, None] * (g + vectors[:, u])
            assert (vals >= 0.009999 * base).all()
            R[:, idx[:, None], other] = vals.astype("float32")
            delta = R[:, idx[:, None], other].astype(float) - g0[idx][:, other]
            gram = delta.transpose(0, 2, 1) @ (delta * w[None, :, None])
            mean_err = abs(w @ delta).max() / w.sum()
            gram_err = abs(gram - gram[0]).max() / w.sum()
            assert mean_err < 1e-7 and gram_err < 1e-7
            cosine = (delta[0] * delta[1:] * w[None, :, None]).sum((1, 2)) / np.trace(gram[0])
            assert abs(cosine.mean()) < 1e-4
            for col, j in enumerate(other):
                rows.append(
                    [
                        v,
                        label,
                        j,
                        scale,
                        energy[col],
                        bound[col],
                        gram[0, col, col],
                        mean_err,
                        gram_err,
                        cosine.mean(),
                        cosine.min(),
                        cosine.max(),
                    ]
                )
    mean_error = abs(R[1:].mean(0, dtype=float) - g0).max()
    assert mean_error < 1e-7 and R.min() > 0 and abs(R.sum(2, dtype=float) - 1).max() < 2e-7
    all_q = np.stack([g0, u0, *R])
    assert (all_q[:, np.arange(len(y)), y] == q["E"][np.arange(len(y)), y]).all()
    names = ["G", "U", "V"] + [f"R{i}" for i in range(draws)]
    audit = pd.DataFrame(
        rows,
        columns="v y column scale energy bound retained mean_err gram_err mean_cos min_cos max_cos".split(),
    )
    audit["row_err"] = mean_error
    ledger = pd.DataFrame(ledgers, columns=["v", "draw", "people", "donor"])
    return dict(zip(names, all_q)), audit, ledger
