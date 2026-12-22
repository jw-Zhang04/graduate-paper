"""Post hoc paired checks on the 48511f8 exports. No training or external files."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
k = HERE.parent
m = k / "mechanism_20261222"
PANELS = {"MOT": ("MOT", "strong"), "WISDM": ("WISDM", "deep"), "HB": ("HB_tree", "HB_deep")}
SEEDS = [9101, 9102, 9103, 9201, 9202, 9203]


def windows(ds):
    if ds == "HB":
        return pd.read_csv(k / "harbox_20261222/results/windows.csv.gz")
    return pd.read_csv(k / "selection/results" / ds / "evaluation.csv.gz")


def teacher(ds, w, panel):
    K = w.y.nunique()
    refs = np.full((len(w), 4, K), np.nan)
    if ds == "HB":
        with np.load(k / "harbox_20261222/results/teacher_outputs.npz") as f:
            for name in f.files:
                if name.startswith(panel[3:]):
                    idx = f["id" + name[-2:]]
                    j = sum(map(int, name[-2:])) - w.fold.values[idx]
                    refs[idx, j] = f[name]
    else:
        file = m / "motion_teacher/MOT.npz" if panel == "strong" else m / "transfer" / f"{panel}.npz"
        with np.load(file) as f:
            for h in range(4):
                for j in range(4):
                    if h != j:
                        refs[(w.fold.values == h) & f["valid"], j] = f[f"original_{h}_{j}"]
    present = np.isfinite(refs).all(2)
    v = present.any(1)
    np.testing.assert_allclose(refs[present].sum(1), 1, atol=2e-6)
    assert (present[v].sum(1) == 3).all() and not present[np.arange(len(w)), w.fold].any()
    r = refs[v][present[v]].reshape(-1, 3, K)
    if ds == "HB":  # T=1 in HARBox, T=2 in the other two exports.
        r = np.sqrt(r.clip(1e-9))
    return r / r.sum(2, keepdims=True), v


def predictions(w, panel, regime="original"):
    z = {a: np.full((6, len(w), w.y.nunique()), np.nan) for a in ["CE", "I", "G", "U", "P", "E"]}
    for h in range(4):
        sub = "original" if regime == "50" and h == 1 else regime
        for i, s in enumerate(SEEDS):
            with np.load(m / "factorial/results" / panel / sub / f"fold{h}_{s}.npz") as f:
                for arm in z:
                    z[arm][i, w.fold == h] = f[arm]
    assert all(np.isfinite(a).all() for a in z.values())
    return z


def saved(w, panel):
    z = np.full((15, 6, len(w)), -1, int)
    with np.load(m / "full_strength/decisions.npz") as f:
        for h in range(4):
            for i, s in enumerate(SEEDS):
                z[:, i, w.fold == h] = f[f"{panel}_{h}_{s}"][:15]
    assert z.min() >= 0 and z.max() < w.y.nunique()
    return z


def group(w, a):
    return pd.DataFrame(a.T).groupby(w.person.values).mean().values


# After centering within person and true activity, remove the true axis.
def project(w, x):
    y = w.y.values
    x = x - pd.DataFrame(x).groupby([w.person.values, y]).transform("mean").values
    j = np.arange(len(w))
    x += x[j, y, None] / (x.shape[1] - 1)
    x[j, y] = 0
    assert np.abs(x.sum(1)).max() < 1e-10
    return 50 * x


def index(w, x, a, b):
    i = np.arange(len(w))
    return group(w, x[i, b] - x[i, a])


def branch(w, x, a, b):
    # Saved order: P, E, V, F0..F11. Reverse the reference for the tree side.
    tree = index(w, -x, a[0], a[1])
    deep = index(w, x, b[0], b[1])
    e = index(w, x, a[1], b[1])
    p = index(w, x, a[0], b[0])
    np.testing.assert_allclose(tree + deep, e - p, atol=1e-10)
    return dict(E=e, P=p, total=e - p, tree=tree, deep=deep, tree_minus_deep=tree - deep)


def f1_parts(w, v, teacher_votes, a, b):
    """Symmetric endpoint accounting for changes from P to E, all test windows."""
    y = w.y.values
    K = w.y.nunique()
    votes = np.zeros((len(w), K))
    votes[v] = teacher_votes
    rows = []
    for ix in w.groupby("person").indices.values():

        def stats(pred):
            yy = np.eye(K)[y[ix]]
            pp = np.eye(K)[pred[:, ix]]
            return (yy * pp).sum(1), pp.sum(1) + yy.sum(0)

        na, da = stats(a)
        nb, db = stats(b)
        aa, bb = a[:, ix], b[:, ix]
        s = np.arange(6)[:, None]
        d = (bb == y[ix]) * 1.0 - (aa == y[ix])
        mass = 100 / K * (na + nb) / (da * db)
        z = 100 / K * (1 / da + 1 / db)[:, y[ix]] * d + mass[s, aa] - mass[s, bb]
        f = 200 * np.mean(nb / db - na / da, 1)
        np.testing.assert_allclose(z.sum(1), f, atol=1e-10)
        wrong = np.where(d > 0, aa, bb)
        same = votes[ix, wrong] * (d != 0)
        correct = votes[ix, y[ix]] * (d != 0)
        other = (d != 0) * v[ix] - correct - same
        parts = [same, correct, other, (d == 0) * v[ix], ~v[ix]]
        split = np.stack([(z * u).sum(1) for u in parts])
        np.testing.assert_allclose(split.sum(0), f, atol=1e-10)
        rows.append(np.vstack([f, split]))
    return np.stack(rows, axis=1)


def matched_reference(w, v, votes):
    # Keep the number of correct votes; average destinations within that stratum.
    u = w[v]
    y = u.y.to_numpy()
    count = np.rint(3 * votes[np.arange(len(y)), y])
    means = pd.DataFrame(votes).groupby([u.person.values, y, count]).transform("mean").values
    np.testing.assert_allclose((votes - means)[np.arange(len(y)), y], 0, atol=1e-10)
    return means


def strict(w, t, d, a, b):
    y = w.y.values
    left, right = t[:, 0], d[:, 0]
    ok = (t == left[:, None]).all(1) & (d == right[:, None]).all(1) & (left != right)
    score = (a == left) * 1.0 + (b == right) - (b == left) - (a == right)
    errors = ok & (left != y) & (right != y) & (a != y) & (b != y) & (a != b)
    net = pd.Series(np.sign(score * errors).sum(0)).groupby(w.person.values).sum()
    n = w[errors.any(0)].person.nunique()
    return dict(
        valid=len(w),
        disagree=ok.sum(),
        own=(score[:, ok] == 2).sum(),
        reverse=(score[:, ok] == -2).sum(),
        both_wrong_teacher_windows=(ok & (left != y) & (right != y)).sum(),
        events=errors.sum(),
        distinct=errors.any(0).sum(),
        people=n,
        wrong_own=(score[errors] == 2).sum(),
        wrong_reverse=(score[errors] == -2).sum(),
        pos=(net > 0).sum(),
        neg=(net < 0).sum(),
        ties=n - (net != 0).sum(),
    )


def walk_events(w, t, d, a, b):
    dom = ((d[:, :, 2] > t[:, :, 2]) & (d[:, :, 0] < t[:, :, 0])).all(1)
    correct = ((t.argmax(2) == 2) & (d.argmax(2) == 2)).all(1)
    walk = w.y.values == 2
    for name, mask in [
        ("all", walk),
        ("improved3", walk & dom),
        ("rest", walk & ~dom),
        ("right6", walk & correct),
    ]:
        # Rows: tree student. Columns: deep student. Down, up, walk, run, stand, sit.
        cm = np.bincount((6 * a[:, mask] + b[:, mask]).ravel(), minlength=36).reshape(6, 6)
        fixed = cm[:, 2].sum() - cm[2, 2]
        harmed = cm[2].sum() - cm[2, 2]
        assert cm.sum() == 6 * mask.sum()
        yield dict(
            subset=name,
            windows=mask.sum(),
            fixed=fixed,
            harmed=harmed,
            changed_wrong=cm.sum() - cm.trace() - fixed - harmed,
            walk_down=cm[2, 0],
            down_walk=cm[0, 2],
            walk_up=cm[2, 1],
            up_walk=cm[1, 2],
            up_down=cm[1, 0],
            down_up=cm[0, 1],
            net_down=cm[:, 0].sum() - cm[0].sum(),
        )


def original(ds, w, v, t, d, a, b):
    u = w[v]
    tree, deep = a[:, :, v], b[:, :, v]
    tv, dv = [np.eye(w.y.nunique())[p.argmax(2)].mean(1) for p in [t, d]]
    x = project(u, dv - tv)
    out = branch(u, x, tree, deep)
    out["F"] = np.mean([index(u, x, tree[i], deep[i]) for i in range(3, 15)], 0)
    out["E-F"] = out["E"] - out["F"]
    out["F-P"] = out["F"] - out["P"]
    soft = project(u, d.mean(1) - t.mean(1))
    out.update({"soft_" + key: s for key, s in branch(u, soft, tree, deep).items()})

    # Swapping the reference here changes no prediction.
    for side, j, ref in [("T", a, tv), ("D", b, dv)]:
        parts = f1_parts(w, v, ref, j[0], j[1])
        for key, arr in zip(
            ["all", "same", "correct", "other", "wrong_swap", "missing"], parts, strict=True
        ):
            out[f"f1_{side}_{key}"] = arr
        for teacher_id, r in [("T", tv), ("D", dv)]:
            actual = parts[1] if side == teacher_id else f1_parts(w, v, r, j[0], j[1])[1]
            ref = matched_reference(w, v, r)
            out["extra_" + side + teacher_id] = actual - f1_parts(w, v, ref, j[0], j[1])[1]
    out["extra_T_own_minus_other"] = out["extra_TT"] - out["extra_TD"]
    out["extra_D_own_minus_other"] = out["extra_DD"] - out["extra_DT"]
    out["extra_interaction"] = out["extra_T_own_minus_other"] + out["extra_D_own_minus_other"]
    return out


def controls(ds, w, v, t, d, a, b, counts):
    u = w[v]
    x = project(u, np.eye(w.y.nunique())[d.argmax(2)].mean(1) - np.eye(w.y.nunique())[t.argmax(2)].mean(1))
    out = {}
    for regime in ["original", "25", "50"] if ds == "MOT" else ["original"]:
        tree, deep = [predictions(w, p, regime) for p in PANELS[ds]]
        np.testing.assert_array_equal(tree["CE"], deep["CE"])
        for arm in tree:
            left, right = [z[arm].argmax(2) for z in [tree, deep]]
            if regime == "original" and arm in ("E", "P"):
                np.testing.assert_array_equal([left, right], [a[int(arm == "E")], b[int(arm == "E")]])
            if regime == "original" and arm == "I":
                counts.append(
                    dict(
                        dataset=ds, arm="I", **strict(u, t.argmax(2), d.argmax(2), left[:, v], right[:, v])
                    )
                )
            out[f"index_{regime}_{arm}"] = index(u, x, left[:, v], right[:, v])
            if ds == "MOT":
                for src, dst in [(2, 0), (0, 2), (2, 2)]:
                    mask = w.y.values == src
                    diff = (right[:, mask] == dst) * 1.0 - (left[:, mask] == dst)
                    out[f"{src}to{dst}_{regime}_{arm}"] = 100 * group(w[mask], diff)
        for prefix in ["index", "2to0"] if ds == "MOT" else ["index"]:
            key = f"{prefix}_{regime}_"
            for base in ("I", "P"):
                out[key + "E-" + base] = out[key + "E"] - out[key + base]
    if ds == "MOT":
        for prefix in ["index", "2to0"]:
            for arm in ["E", "I", "E-I", "E-P"]:
                out[f"{prefix}_dose_{arm}"] = out[f"{prefix}_50_{arm}"] - out[f"{prefix}_25_{arm}"]
    return out


def summarize(measures):
    # Pair the methods, teachers and seeds within each dataset. Keep the fitted models fixed.
    rng = np.random.default_rng(20261223)
    data = defaultdict(list)
    for ds, items in measures.items():
        n = len(items["total"])

        def weights(size):
            return rng.multinomial(size, np.ones(size) / size, size=25000) / size

        users, seeds = weights(n), weights(6)
        for metric, arr in items.items():
            assert arr.shape == (n, 6)
            data[metric].append((ds, arr.mean(1), ((users @ arr) * seeds).sum(1)))
    for metric, items in data.items():

        def row(label, people, mean, samples):
            lo, hi = np.quantile(samples, [0.025, 0.975])
            return dict(
                dataset=label,
                metric=metric,
                mean=mean,
                lo=lo,
                hi=hi,
                n=len(people),
                up=(people > 1e-9).sum(),
                down=(people < -1e-9).sum(),
            )

        for ds, people, samples in items:
            yield row(ds, people, people.mean(), samples)
        if len(items) == 3:
            people = np.concatenate([p for _, p, _ in items])
            yield row(
                "equal3",
                people,
                np.mean([p.mean() for _, p, _ in items]),
                np.mean([s for _, _, s in items], 0),
            )


def main():
    results = {}
    counts = []
    walks = []
    stored = pd.read_csv(m / "full_strength/people.csv.gz")
    for ds, (p, q) in PANELS.items():
        w = windows(ds)
        t, v = teacher(ds, w, p)
        d, v2 = teacher(ds, w, q)
        np.testing.assert_array_equal(v, v2)
        a, b = saved(w, p), saved(w, q)
        counts.append(
            dict(dataset=ds, arm="E", **strict(w[v], t.argmax(2), d.argmax(2), a[1][:, v], b[1][:, v]))
        )
        out = original(ds, w, v, t, d, a, b)
        for side, panel in [("T", p), ("D", q)]:
            g = stored[stored.panel == panel]
            expected = (g.E - g.P).groupby([g.person, g.seed]).mean().unstack()
            np.testing.assert_allclose(out[f"f1_{side}_all"], expected[SEEDS], atol=1e-9)
        if ds != "HB":
            out.update(controls(ds, w, v, t, d, a, b, counts))
            np.testing.assert_allclose(out["index_original_E-P"], out["total"], atol=1e-10)
        if ds == "MOT":
            assert v.all()
            walk = w.y.values == 2
            for label in [0, 1, 2]:
                delta = (d[walk].argmax(2) == label) * 1.0 - (t[walk].argmax(2) == label)
                by_person = 100 * group(w[walk], delta.mean(1)[None])
                out[f"teacher_walk_{label}"] = np.repeat(by_person, 6, axis=1)
            for arm, i in [("E", 1), ("P", 0)]:
                walks.extend(dict(arm=arm, **x) for x in walk_events(w, t, d, a[i], b[i]))
        results[ds] = out

    measures = pd.DataFrame(summarize(results))
    measures.to_csv(HERE / "paired.csv", index=False, float_format="%.9f")
    pd.DataFrame(counts).to_csv(HERE / "strict.csv", index=False)
    pd.DataFrame(walks).to_csv(HERE / "walk.csv", index=False)
    cells = pd.read_csv(m / "full_strength/cells.csv")
    rows = []
    for panel, g in cells[cells.can_reassign].groupby("panel"):
        x = g[["E-F_net_B", "E-F_F1"]]
        centered = x - x.groupby(g.h).transform("mean")
        f1 = x.loc[x["E-F_net_B"] > 1e-10, "E-F_F1"]
        rows.append(
            dict(
                panel=panel,
                eligible=len(g),
                B_up=len(f1),
                F1_down_if_B_up=(f1 < 0).sum(),
                F1_up_if_B_up=(f1 > 0).sum(),
                r=x.corr().iloc[0, 1],
                within_fold_r=centered.corr().iloc[0, 1],
            )
        )
    pd.DataFrame(rows).to_csv(HERE / "cells.csv", index=False)
    print(measures.query("dataset=='equal3' and metric in ['total','tree','deep','extra_interaction']"))


if __name__ == "__main__":
    main()
