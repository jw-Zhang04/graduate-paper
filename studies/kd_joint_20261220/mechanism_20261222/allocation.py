"""Permute the person-by-action means inside the same synchronized odds family."""
from math import lcm
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VIEWS = ROOT / "reviewer_20261222/views/results"
OUT = HERE / "results"
sys.path.insert(0, str(VIEWS.parent))
from train_pairs import FOLDS, SEEDS, PANELS, ce, np, pd, torch, project, steps, inputs, streams, solve
from design import balanced


def tables(panel):
    if panel == "AICOS":
        path, ext = ROOT / "independent_20261222/results", ".csv"
    else:
        path, ext = ROOT / "selection/results" / PANELS[panel], ".csv.gz"
    return tuple(pd.read_csv(path / (key + ext)) for key in ("train", "evaluation"))


def appearances(train, ids):
    weight = ce.weights(train.person.to_numpy(), train.y.to_numpy(), train.y.nunique())
    n = np.bincount(ids, minlength=len(train))
    assert n.min() > 0
    w = (weight / n)[ids]
    t = train.iloc[ids].reset_index(drop=True)
    g = t.groupby(["person", "y"]).ngroup().to_numpy()
    np.testing.assert_allclose(np.bincount(g, weights=w), 1, atol=1e-10, rtol=0)
    return t, g, w


def total(x, g, w):
    return np.stack([np.bincount(g, w * a) for a in x.T], axis=1)


def allocate(t, g, w, E, P, h, seed):
    y = t.y.to_numpy()
    ix = np.arange(len(y)), y
    groups = t[["person", "fold", "y"]].groupby(g).first()
    m = total(E, g, w)
    m[np.arange(len(m)), groups.y] = 0
    people = groups.groupby("fold").person.nunique()
    draws = lcm(*people)
    assert h not in people.index
    margins = np.zeros((1 + draws, *m.shape))
    shared = np.zeros_like(m)
    rows = []
    for v, group in groups.groupby("fold"):
        u = np.sort(group.person.unique())
        maps = np.vstack([np.arange(len(u)), balanced(len(u), draws, h, v, seed)])
        for label, act in group.groupby("y"):
            np.testing.assert_array_equal(act.person, u)
            j = act.index.to_numpy()
            a = m[j]
            base = a.sum(1)[:, None] * a.sum(0) / a.sum()
            shared[j] = base
            b = a - base
            np.testing.assert_allclose(b.sum(0), 0, atol=1e-14)
            neg = b.min(0) < 0
            s = min(1., .99 * np.min(base.min(0)[neg] / -b.min(0)[neg])) if neg.any() else 1.
            assigned = base + s * b[maps]
            assert (assigned >= .009999 * base).all()
            np.testing.assert_allclose(assigned[1:].mean(0), base, atol=1e-13)
            margins[:, j] = assigned
            rows.append(dict(v=v, y=label, people=len(j), scale=s, energy=(b*b).sum(),
                             kept=s*s*(b*b).sum()))
    shared[np.arange(len(m)), groups.y] = total(P, g, w)[np.arange(len(m)), groups.y]
    np.testing.assert_allclose(shared, total(P, g, w), atol=2e-7, rtol=0)

    # The existing scaler uses unweighted column sums. Scale each row by its
    # exposure weight divided by the mean weight of its person-action group.
    factor = (w * np.bincount(g)[g])[:, None]
    scaled = E * factor
    targets = {"P": P, "E": E}
    check = 0.
    for name, goal in zip(["V"] + [f"R{j}" for j in range(draws)], margins):
        q = (project(scaled, goal[g], t) / factor).astype("float32")
        mass = total(q, g, w)
        mass[np.arange(len(m)), groups.y] = 0
        check = max(check, float(abs(mass - goal).max()))
        targets[name] = q
    targets["A"] = np.mean([targets[f"R{j}"] for j in range(draws)], axis=0,
                           dtype=np.float64).astype("float32")
    check = max(check, float(abs(total(targets["A"], g, w) - shared).max()))
    assert check < 2e-7, check
    for q in targets.values():
        assert q.min() > 0 and abs(q.sum(1, dtype=float) - 1).max() < 2e-7
        np.testing.assert_array_equal(q[ix], E[ix])
    return targets, pd.DataFrame(rows), check
