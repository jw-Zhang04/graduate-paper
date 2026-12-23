"""Two KL projections for paired student supervision. No test predictions or labels."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from allocation import project, total

SMOOTH = 0.10
SOFT = 0.50


def balance_mass(odds, group, weight, budget):
    # Bounds for the common log-odds shift in each group, even for extreme teachers.
    hi = np.full(group.max() + 1, -np.inf)
    lo = -hi
    np.maximum.at(hi, group, logit(budget) - odds)
    np.minimum.at(lo, group, logit(budget) - odds)
    goal = budget * np.bincount(group, weight)
    for _ in range(45):
        mid = (hi + lo) / 2
        below = np.bincount(group, weight * expit(odds + mid[group])) < goal
        lo[below] = mid[below]
        hi[~below] = mid[~below]
    return expit(odds + mid[group])


def balance_rivals(base, frame, weight):
    # Reuse the original non-target scaler. Scaling rows embeds the loss weights.
    g = frame.groupby(["person", "y"]).ngroup().to_numpy()
    factor = (weight / np.bincount(g, weight)[g] * np.bincount(g)[g])[:, None]
    return project(base * factor, np.ones_like(base), frame) / factor


def teacher_parts(e, frame):
    y = frame.y.to_numpy()
    assert frame.index.equals(pd.RangeIndex(len(e))) and len(frame) == len(e)
    assert e.min() > 0 and np.max(abs(e.sum(1, dtype=float) - 1)) < 2e-7
    one = np.eye(e.shape[1])[y]
    others = e * (1 - one)
    odds = np.log(others.sum(1)) - np.log(e[np.arange(len(y)), y].astype(float))
    return one, others / others.sum(1, keepdims=True), odds


def projected(parts, frame, weight):
    one, rivals, odds = parts
    k = one.shape[1]
    g = frame.groupby(["person", "y"]).ngroup().to_numpy()
    budget = SMOOTH * (1 - 1 / k) / SOFT
    mass = balance_mass(odds, g, weight, budget)[:, None]
    base = one * (1 - mass) + mass * rivals
    soft = balance_rivals(base, frame, weight)
    target = (1 - SOFT) * one + SOFT * soft
    conf = one * (1 - SOFT * mass) + SOFT * mass * (1 - one) / (k - 1)
    ls = (1 - SMOOTH) * one + SMOOTH / k
    assert np.all((one * target).sum(1) > 0.5)
    np.testing.assert_allclose(target[one > 0], conf[one > 0], atol=1e-12, rtol=0)
    checks = []
    for q in (target, conf):
        stored = q.astype("float32")
        err = total(stored - ls, g, weight) / np.bincount(g, weight)[:, None]
        checks.append(np.abs(err).max())
        assert stored.min() > 0 and abs(stored.sum(1, dtype=float) - 1).max() < 2e-7
    assert max(checks) < 1e-7
    return target, conf, ls, max(checks)


def targets(e, frame, design, batch):
    parts = teacher_parts(e, frame)
    one, _, _ = parts
    pi = balance_rivals(e.astype(float), frame, design).astype("float32")
    np.testing.assert_array_equal(pi[one > 0], e[one > 0])
    assert pi.min() > 0 and abs(pi.sum(1, dtype=float) - 1).max() < 2e-7
    g = frame.groupby(["person", "y"]).ngroup().to_numpy()
    k = e.shape[1]
    uniform = (1 - one) / (k - 1)
    err = total(pi * (1 - one) - uniform * (e * (1 - one)).sum(1, keepdims=True), g, design)
    assert abs(err).max() < 1e-7
    p2, conf, ls, bound = projected(parts, frame, batch)
    fold, _, _, fold_bound = projected(parts, frame.assign(person=frame.fold), batch)

    def variation(x, group):
        mass = np.bincount(group, batch)
        mean = total(x, group, batch) / mass[:, None]
        return np.average(np.square(x - mean[group]).sum(1), weights=batch)

    # Remaining person-dependent true-class variation in P, within scoring fold and action.
    truth = (one * e).sum(1, keepdims=True)
    f = frame.groupby(["fold", "y"]).ngroup().to_numpy()
    between = variation(truth, f) - variation(truth, g)

    def rms(a):
        return np.sqrt(np.average((a * a).sum(1), weights=batch))

    stats = dict(
        mean_error=max(bound, fold_bound),
        pi_error=abs(err).max(),
        old_true_sd=100 * np.sqrt(max(0, between)),
        p2_vs_c=rms(p2 - conf),
        p2_vs_ls=rms(p2 - ls),
        p2_vs_fold=rms(p2 - fold),
    )
    result = dict(P2=p2, C=conf, Fold=fold, LS10=ls)
    return pi, {a: x.astype("float32") for a, x in result.items()}, stats


def check():
    # Group-wise shifts in difficulty and conditional log odds must both vanish.
    rng = np.random.default_rng(112)
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2])
    frame = pd.DataFrame(dict(y=y, person=[0, 0, 0, 1, 1, 0, 0, 0, 1], fold=0))
    e = rng.dirichlet([1, 2, 3], len(y))
    w = rng.uniform(0.01, 2, len(y))
    one, r, l = teacher_parts(e, frame)
    g = frame.groupby(["person", "y"]).ngroup().to_numpy()
    q, c, ls, _ = projected((one, r, l), frame, w)
    shifts = rng.normal(size=(4, 3))[g]
    shifted = r * np.exp(shifts)
    shifted /= shifted.sum(1, keepdims=True)
    mass = expit(l + rng.normal(size=4)[g])[:, None]
    changed = one * (1 - mass) + shifted * mass
    again = projected(teacher_parts(changed, frame), frame, w)[0]
    np.testing.assert_allclose(q, again, rtol=0, atol=1e-9)
    np.testing.assert_allclose(q[-1], ls[-1], atol=1e-10)
    soft = (q - (1 - SOFT) * one) / SOFT
    projected_again = projected(teacher_parts(soft, frame), frame, w)[0]
    np.testing.assert_allclose(q, projected_again, atol=1e-9, rtol=0)
    np.testing.assert_allclose(((q - c) * (c - ls)).sum(1), 0, atol=1e-12)
    constant = projected(teacher_parts(np.tile([0.7, 0.2, 0.1], (len(y), 1)), frame), frame, w)[0]
    np.testing.assert_allclose(constant, ls, atol=1e-10, rtol=0)
    # The two people doing action 0 attain the fixed-true-class lower bound under PI.
    pi = balance_rivals(e, frame, w)
    means = total(pi, g, w) / np.bincount(g, w)[:, None]
    gap = means[g[0]] - means[g[3]]
    assert abs(gap[0]) > 1e-3
    np.testing.assert_allclose(gap @ gap, 1.5 * gap[0] ** 2, rtol=0, atol=1e-10)
    assert np.max(abs(q - c)) > 0.001 and np.max(abs(c - ls)) > 0.001
    z = rng.normal(size=q.shape)
    np.testing.assert_allclose(
        (w[:, None] * (q - ls) * z).sum(), (w[:, None] * (q - ls) * (z + shifts)).sum(), atol=1e-9
    )
    print("Projection invariance, idempotence, orthogonality and loss identities passed.")


if __name__ == "__main__":
    check()
