"""Target and gradient checks on unequal weights, singleton groups and two different batch layouts."""
import numpy as np
import pandas as pd
from scipy.special import softmax

from candidates import cone, shared, p2_at_budget, edge_data, pair_loss, kd_loss, torch, F
from common import old, teacher_parts, projected, tc
from methods import structured
from checks import check_objectives, check_means


def compare_pair(t, q, w, k):
    n = len(t)
    batch = n // 2
    weights = torch.tensor(w)
    y = torch.tensor(t.y.to_numpy(), dtype=torch.long)
    data, _ = edge_data(t, w, k, batch)
    ids = t.groupby(["person", "y"]).ngroup().to_numpy()
    z = torch.randn(batch, k, dtype=torch.double, requires_grad=True)
    for start in (0, batch):
        ix = torch.arange(batch) + start
        u = weights[ix]
        for zero in [True, False]:
            logs = torch.tensor(np.log(q))
            if zero:
                logs.zero_()
            actual = pair_loss(data, 0.25)("a", z, ix, y, weights, {"a": logs})[0]
            hard = (u * F.cross_entropy(z, y[ix], reduction="none")).sum()
            soft = z.sum() * 0
            a, b = torch.triu_indices(k, k, 1)
            for i in range(batch):
                group = ids[start + i]
                for j in range(i + 1, batch):
                    if ids[start + j] != group:
                        continue
                    h = u[i] * u[j] / u[ids[start : start + batch] == group].sum()
                    v = torch.full_like(z[0, a], 0.5)
                    if not zero:
                        x1, x2 = torch.tensor(q[start + i]), torch.tensor(q[start + j])
                        ab, ba = x1[a] * x2[b], x1[b] * x2[a]
                        v = ab / (ab + ba)
                    d = (z[i, a] - z[i, b] - z[j, a] + z[j, b]) / 2
                    soft = soft + h * (F.softplus(d) - d * v).mean()
            expected = 0.75 * hard + 0.25 * 8 * (k - 1) / k * soft
            torch.testing.assert_close(actual, expected, atol=2e-7, rtol=0)
            torch.testing.assert_close(
                torch.autograd.grad(actual, z)[0], torch.autograd.grad(expected, z)[0], atol=2e-7, rtol=0
            )
        e = {"a": torch.tensor(q)}
        original = old.objective("KD10", 0.2)("a", z, ix, y, weights, e)[0]
        replay = kd_loss(0.1)("a", z, ix, y, weights, e)[0]
        torch.testing.assert_close(original, replay, atol=0, rtol=0)


def check(k):
    rng = np.random.default_rng(1059 + k)
    batch = 48
    n = 2 * batch
    w = rng.uniform(0.1, 1, (2, batch))
    w = (w / w.sum(1, keepdims=True)).ravel()
    y = np.arange(n) % k
    u = rng.integers(0, 5, n)
    t = pd.DataFrame(dict(person=u, y=y, fold=u % 2))
    q = softmax(rng.normal(size=(n, k)), axis=1)
    compare_pair(t, q, w, k)
    parts = teacher_parts(q, t)
    plain = projected(parts, t, w)[0].astype("float32")
    np.testing.assert_array_equal(p2_at_budget(parts, t, w, 0.1 * (1 - 1 / k)), plain)
    for lam in (0.5, 0.25, 0.1):
        out, err = shared(parts, t, w, lam)
        prev = structured(q, t, w, u, lam)[0]["P2"]
        np.testing.assert_array_equal(out[np.arange(n), y], prev[np.arange(n), y])
        assert err < 1e-7
    out, budget, err = cone(q, t, w)
    g = t.groupby(["person", "y"]).ngroup().to_numpy()
    mu = tc.total(out, g, w) / np.bincount(g, w)[:, None]
    ref = p2_at_budget(parts, t, w, budget)
    np.testing.assert_allclose(tc.total(ref, g, w) / np.bincount(g, w)[:, None], mu, atol=1e-7)
    shifts = rng.normal(size=(g.max() + 1, k))[g]
    np.testing.assert_allclose(cone(softmax(2.7 * np.log(q) + shifts, axis=1), t, w)[0], out, atol=1e-7)
    np.testing.assert_array_equal(cone(softmax(shifts, axis=1), t, w)[0], np.eye(k)[y])
    print(k, "classes: objectives, controls and gradients passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(261227)
    for k in (5, 6):
        check_objectives(k)
        check_means(k)
        check(k)
