"""Re-score the two external controls and check what was optimized. No model training."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

HERE = Path(__file__).resolve().parent
P = HERE.parent / "mechanism_20261222/projection"
A = P / "relations/confidence"
sys.path.insert(0, str(A))
from evaluate import manifest, SEEDS, REPEAT, PANELS, read_logits, contrasts
from risk_gate import incidence, mixer, lower_bound, validation


def f1(cm):
    return 200 * (cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean()


def check_inner(ds, h, gate, controls, train):
    x, d, y, w = validation(ds, h)
    k = x.shape[1]
    b = incidence(k)
    good = x.argmax(1) == y
    weights = np.stack([good, ~good]) * w
    weights /= weights.sum(1, keepdims=True)
    base = softmax(x, axis=1)
    edges = controls[ds + "_edges"][h]
    bias = controls[ds + "_bias"][h]
    assert np.max(np.abs(np.r_[edges, bias])) <= 1 + 1e-10
    assert np.all((gate >= 0) & (gate <= 1))

    def gap(delta, coeff, feat, *, signed=False):
        prob = softmax(x + delta, axis=1)
        loss = weights @ np.log((base / prob)[np.arange(len(y)), y])
        derivative = prob - np.eye(k)[y]
        jac = weights @ (derivative if feat is None else (derivative @ b.T) * feat)
        # The existing bound uses [0,1]. Reparameterize the two [-1,1] controls.
        if signed:
            coeff, jac = (coeff + 1) / 2, 2 * jac
        diff = loss.max() - lower_bound(coeff, loss, jac)
        assert -1e-10 <= diff < 1e-7
        return diff

    change = d @ mixer(gate, k)
    op = mixer(edges, k)
    ratio = np.sqrt((w @ np.square(change).sum(1)) / (w @ np.square(x @ op).sum(1)))
    g = (x + change).argmax(1)
    step = controls[ds + "_step"][h]
    assert 0 <= step <= 1
    risk = bias * step
    assert w @ (good & ((x + risk).argmax(1) != y)) <= w @ (good & (g != y)) + 1e-10

    # validation concatenates two seeds per validation fold. Score each person/seed separately.
    blocks = [train[train.fold == v] for v in sorted(set(train.fold) - {h}) for _ in range(2)]
    np.testing.assert_array_equal(np.concatenate([t.y for t in blocks]), y)
    groups, offset = [], 0
    for t in blocks:
        groups.extend(ix + offset for ix in t.groupby("person").indices.values())
        offset += len(t)

    def macro(pred):
        return np.mean([f1(np.bincount(k * y[i] + pred[i], minlength=k*k).reshape(k, k)) for i in groups])

    full = (x + d).argmax(1)
    checks = dict(panel=ds, h=h, Guard_gap=gap(change, gate, d @ b.T / k),
                  Edges_gap=gap(x @ op, edges, x @ b.T / k, signed=True),
                  Bias_gap=gap(bias, bias, None, signed=True),
                  Edges_ratio=ratio, LS10_F1=macro(x.argmax(1)), Full_F1=macro(full), Guard_F1=macro(g),
                  recoverable=((g == x.argmax(1)) & ~good & (full == y)).sum())
    return ratio * op, bias, risk, checks


def score(ds, controls, gates, checks):
    frame = manifest(ds)
    train = pd.read_csv(HERE.parent / ("independent_20261222/results/train.csv" if ds == "AICOS"
                                      else f"selection/results/{ds}/train.csv.gz"))
    by_fold = []
    for h in range(4):
        gate = gates.loc[(gates.panel == ds) & (gates.h == h), "g"].values
        op, bias, risk, check = check_inner(ds, h, gate, controls, train)
        checks.append(check)
        by_fold.append((op, bias, risk))

    for repeat, seeds in [(False, SEEDS), (True, REPEAT)]:
        src = A / f"{ds}_repeat.npz" if repeat else P / f"{ds}.npz"
        z = read_logits(src, ["LS10"], frame, seeds)["LS10"]
        q = read_logits(src if repeat else A / f"{ds}.npz", ["Guard", "Full"], frame, seeds)
        q["LS10"] = z
        for name in ["EdgesRMS", "Bias", "BiasRisk"]:
            q[name] = z.copy()
        for h, ix in frame.groupby("fold").indices.items():
            op, bias, risk = by_fold[h]
            q["EdgesRMS"][:, ix] += z[:, ix] @ op
            q["Bias"][:, ix] += bias
            q["BiasRisk"][:, ix] += risk
        q["BiasGuard"] = q["Guard"] + (q["Bias"] - z)
        y = frame.y.values
        old = z.argmax(2) == y
        k = z.shape[2]
        for name, logits in q.items():
            assert np.isfinite(logits).all()
            pred = logits.argmax(2)
            loss = logsumexp(logits, axis=2) - logits[:, np.arange(len(y)), y]
            for u, ix in frame.groupby("person").indices.items():
                for i, seed in enumerate(seeds):
                    cm = np.bincount(k*y[ix] + pred[i, ix], minlength=k*k).reshape(k, k)
                    good, right = old[i, ix], pred[i, ix] == y[ix]
                    yield dict(panel=ds, h=frame.fold.iloc[ix[0]], seed=seed, person=u, arm=name,
                               F1=f1(cm), equal_F1=f1(cm / cm.sum(1, keepdims=True)),
                               NLL=loss[i, ix].mean(), fixed=100*(right & ~good).mean(),
                               harmed=100*(~right & good).mean())


def endpoints():
    logs = pd.concat([pd.read_csv(A / file) for file in ["training.csv", "repeat_training.csv"]])
    p2 = pd.read_csv(P / "training.csv")
    for ds in PANELS:
        tab = manifest(ds)
        n = tab.groupby("fold").person.nunique()
        for name, data in [("LS10", logs), ("P2", p2)]:
            t = data[data.panel == ds]
            held = t.h.map(n)
            assert len(t) == (36 if name == "LS10" else 24)
            row = dict(panel=ds, arm=name, fits=len(t), held_down=(t.held_end < t.held_mid).sum(),
                       fit_up_held_down=((t.fit_end > t.fit_mid) & (t.held_end < t.held_mid)).sum())
            for when in ["mid", "end"]:
                row["fit_" + when] = np.average(t["fit_" + when], weights=n.sum() - held)
                row["held_" + when] = np.average(t["held_" + when], weights=held)
            yield row


if __name__ == "__main__":
    gates = pd.read_csv(A / "gates.csv")
    checks = []
    with np.load(HERE / "controls.npz", allow_pickle=False) as inputs:
        data = pd.DataFrame(row for ds in PANELS for row in score(ds, inputs, gates, checks))
    keys = ["panel", "h", "person", "seed", "arm"]
    cols = ["F1", "NLL", "fixed", "harmed"]
    ref = pd.read_csv(A / "people.csv.gz").set_index(keys)
    keys0 = data[data.arm.isin(["LS10", "Guard", "Full"])].set_index(keys)
    assert len(data) == 112 * 9 * 7 and not data.duplicated(keys).any()
    np.testing.assert_allclose(keys0[cols], ref.loc[keys0.index, cols], atol=1e-10, rtol=0)
    inner = pd.DataFrame(checks)
    choice = pd.read_csv(A / "choice.csv").set_index(["panel", "h"])
    np.testing.assert_allclose(inner.Guard_gap, choice.loc[inner.set_index(["panel", "h"]).index, "bound_gap"],
                               atol=1e-10, rtol=0)
    levels = data.groupby(["panel", "arm"])[cols + ["equal_F1"]].mean()
    levels.to_csv(HERE / "levels.csv", float_format="%.9f")
    print(levels.groupby("arm").mean().round(6))
    pairs = ["Guard-EdgesRMS", "Guard-BiasRisk", "BiasGuard-Bias", "Guard-Full", "Guard-LS10"]
    stats = [contrasts(data, metric, pairs, {"tree4": PANELS}, tuple(SEEDS) + tuple(REPEAT))
             for metric in ("F1", "equal_F1", "NLL")]
    pd.concat(stats).to_csv(HERE / "comparisons.csv", index=False, float_format="%.9f")
    inner.to_csv(HERE / "inner.csv", index=False)
    pd.DataFrame(endpoints()).to_csv(HERE / "endpoints.csv", index=False, float_format="%.6f")
