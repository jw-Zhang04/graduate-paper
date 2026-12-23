"""Training-fold minimax fit with an independent lower bound for the convex optimum."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from panel_records import save_panel
K = HERE.parents[3]
REPEAT = (612241, 612242, 612243)
PANELS = ("KU", "MOT", "WISDM", "AICOS")


def incidence(k):
    i, j = np.triu_indices(k, 1)
    return np.eye(k)[i] - np.eye(k)[j]


def mixer(g, k):
    b = incidence(k)
    return (b.T * g) @ b / k


def validation(ds, h):
    name = (
        K / "independent_20261222/results/train.csv"
        if ds == "AICOS"
        else K / "selection/results" / ds / "train.csv.gz"
    )
    tab = pd.read_csv(name)
    assert tab.groupby("person").fold.nunique().eq(1).all()
    block = []
    with np.load(HERE / f"{ds}_inner.npz") as predictions:
        for v in sorted(set(tab.fold) - {h}):
            val = tab[tab.fold == v]
            assert set(val.person).isdisjoint(tab.loc[tab.fold == h, "person"])
            for s in (24101, 24102):
                z, u = predictions[f"h{h}_v{v}_{s}"]
                assert len(z) == len(val)
                block.append((z, u, val.y.values, val.person.values))
    z, u, y, person = map(np.concatenate, zip(*block))
    _, idx, n = np.unique(person, return_inverse=True, return_counts=True)
    w = 1 / n[idx] / len(n)
    return z.astype(float), u.astype(float) - z, y, w


def lower_bound(g, loss, jac):
    # Maximize the weighted tangent lower bound. Its slope only changes at a sign switch.
    a, b = jac
    ix = a != b
    mix = np.r_[0.0, 1.0, -b[ix] / (a[ix] - b[ix])]
    t = mix[(mix >= 0) & (mix <= 1)]
    q = np.c_[t, 1 - t]
    return (q @ (loss - jac @ g) + np.minimum(0, q @ jac).sum(1)).max()


def fit(z, features, y, w):
    k = z.shape[1]
    b = incidence(k)
    correct = z.argmax(1) == y
    groups = np.stack([correct, ~correct]) * w
    groups /= groups.sum(1, keepdims=True)
    ii = np.arange(len(y)), y
    original = logsumexp(z, axis=1) - z[ii]
    feat = features / k

    def evaluate(g):
        value = z + (feat * g) @ b
        lse = logsumexp(value, axis=1)
        diff = groups @ (lse - value[ii] - original)
        grad = np.exp(value - lse[:, None])
        grad[ii] -= 1
        return diff, groups @ ((grad @ b.T) * feat)

    # Scale losses from nats to millinats for SLSQP. The last variable bounds both risks.
    def constraint(q):
        return q[-1] - 1000 * evaluate(q[:-1])[0]

    def grad(q):
        return np.c_[-1000 * evaluate(q[:-1])[1], np.ones(2)]

    m = len(b)
    init = np.zeros(m + 1)
    res = minimize(
        lambda q: q[-1],
        init,
        jac=lambda q: np.r_[np.zeros(m), 1.0],
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m + [(None, None)],
        constraints=dict(type="ineq", fun=constraint, jac=grad),
        options=dict(ftol=1e-10, maxiter=250),
    )
    g = res.x[:-1]
    loss, jac = evaluate(g)
    gap = loss.max() - lower_bound(g, loss, jac)
    assert -1e-10 <= gap <= 1e-6 and loss.max() <= 1e-8, (res.message, gap, loss)
    return g, loss, gap


def choose(ds, h):
    z, d, y, w = validation(ds, h)
    k = z.shape[1]
    b = incidence(k)
    x = z @ b.T
    signal = d @ b.T
    slopes = (w @ (signal * x)) / (w @ (x * x))
    gate, loss, gap = fit(z, signal, y, w)
    scale, ctrl, gap2 = fit(z, x * slopes, y, w)
    base = d - d.mean(1, keepdims=True)
    change = d @ mixer(gate, k)
    np.testing.assert_allclose(d @ mixer(np.ones_like(gate), k), base, atol=1e-12)
    assert np.linalg.eigvalsh(mixer(gate, k)).max() <= 1 + 1e-10
    dose = np.sqrt((w @ np.square(change).sum(1)) / (w @ np.square(base).sum(1)))
    assert 0 <= dose <= 1 + 1e-10
    details = dict(
        panel=ds,
        h=h,
        dose=dose,
        ok=loss[0],
        wrong=loss[1],
        bound_gap=gap,
        scale_ok=ctrl[0],
        scale_wrong=ctrl[1],
        scale_bound_gap=gap2,
    )
    return (
        pd.DataFrame(
            dict(
                panel=ds,
                h=h,
                i=np.triu_indices(k, 1)[0].astype("int64"),
                j=np.triu_indices(k, 1)[1].astype("int64"),
                g=gate,
                slope=slopes,
                scale=scale,
            )
        ),
        details,
    )


def run(ds):
    coefs, logs = zip(*(choose(ds, h) for h in range(4)))
    save_panel(HERE / "gates.csv", pd.concat(coefs))
    table = pd.DataFrame(logs)
    save_panel(HERE / "choice.csv", table)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    for ds in sys.argv[1:] or PANELS:
        assert ds in PANELS
        run(ds)
