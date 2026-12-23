"""Read numeric arrays only. Compare 7f41489 local GPU results with the external CPU study."""
from pathlib import Path
import io
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
K = HERE.parent
R = K / "mechanism_20261222/projection/relations"
SEEDS = (9101, 9102, 9103, 9201, 9202, 9203)


def nll(z, y):
    return logsumexp(z, axis=1) - z[np.arange(len(y)), y]


def f1(y, p, k):
    cm = np.bincount(k * y + p, minlength=k * k).reshape(k, k)
    return 200 * np.mean(cm.diagonal() / (cm.sum(0) + cm.sum(1)))


def score(z, y, persons):
    z = z.astype(float)
    pred = z.argmax(axis=1)
    w = 1 / np.bincount(persons)[persons]
    loss = nll(z, y)
    dyn = y < 4
    within = loss.copy()
    within[dyn] = nll(z[dyn, :4], y[dyn])
    within[~dyn] = nll(z[~dyn, 4:], y[~dyn] - 4)
    group = loss - within
    assert group.min() > -1e-10
    g = np.c_[logsumexp(z[:, :4], axis=1), logsumexp(z[:, 4:], axis=1)]
    np.testing.assert_allclose(group, nll(g, (~dyn).astype(int)), atol=1e-10)
    for u in np.unique(persons):
        take = persons == u
        # Temperature check only. Five OTHER labelled outer users set each inverse temperature.
        a, b, wt = z[~take], y[~take], w[~take]
        yy = a[np.arange(len(b)), b]

        def slope(t):
            return wt @ ((softmax(t * a, axis=1) * a).sum(1) - yy)

        beta = brentq(slope, 0.05, 12)
        calibrated = z[take] * beta
        target = y[take]
        dm = target < 4
        raw_cal = nll(calibrated, target)
        c_dynamic = nll(calibrated[dm, :4], target[dm]).sum() / len(target)
        c_static = nll(calibrated[~dm, 4:], target[~dm] - 4).sum() / len(target)
        walk = take & (y == 2)
        motion = take & dyn
        triangle = take & (y < 3)
        gap = z[triangle, :2].max(1) - z[triangle, 2]
        stairs = y[triangle] < 2
        m = stairs.sum()
        auc = (rankdata(gap)[stairs].sum() - m * (m + 1) / 2) / (m * (~stairs).sum())
        yield dict(
            person=u,
            F1=f1(y[take], pred[take], 6),
            walkstairs=100 * (pred[walk] < 2).mean(),
            four_F1=f1(y[motion], z[motion, :4].argmax(1), 4),
            walk_only=100 * (z[walk, :3].argmax(1) < 2).mean(),
            auc=100 * auc,
            NLL=loss[take].mean(),
            calibrated=raw_cal.mean(),
            cal_between=raw_cal.mean() - c_dynamic - c_static,
            cal_static=c_static,
            cal_dynamic=c_dynamic,
            between=group[take].mean(),
            dynamic=within[motion].sum() / take.sum(),
            static=within[take & ~dyn].sum() / take.sum(),
        )


def dispersion(z, y):
    """Exact mean loss = loss of mean logits + mean reverse KL around this prediction."""
    mean = z.mean(0)
    center = nll(mean, y)
    raw = np.mean([nll(x, y) for x in z], 0)
    gap = raw - center
    logp = mean - logsumexp(mean, axis=1, keepdims=True)
    logq = z - logsumexp(z, axis=2, keepdims=True)
    np.testing.assert_allclose(gap, ((logp - logq) * np.exp(logp)).sum(2).mean(0), atol=1e-10)
    return raw.mean(), center.mean(), gap.mean()


def seed_metrics(stacks, df, h):
    y = df.y.to_numpy()
    for name, v in stacks.items():
        for u, ix in df.groupby("person").indices.items():
            z = np.stack(v).astype(float)[:, ix]
            raw, center, gap = dispersion(z, y[ix])
            mask = y[ix] < 4
            dyn = np.array(dispersion(z[:, mask, :4], y[ix][mask])) * mask.mean()
            yield dict(
                h=h,
                person=u,
                arm=name[:2],
                NLL=raw,
                center=center,
                dispersion=gap,
                dynamic=dyn[0],
                dyn_center=dyn[1],
                dyn_dispersion=dyn[2],
            )


def paths(archive):
    df = pd.read_csv(K / "selection/results/MOT/evaluation.csv.gz")
    other = pd.read_csv(io.BytesIO(archive.read("study/motion_eval.csv.gz")), compression="gzip")
    pd.testing.assert_frame_equal(df[other.columns], other)
    data = []
    aggregate = []
    for h, sub in df.groupby("fold"):
        stacks = {}
        for s in SEEDS:

            def arrays(name):
                with np.load(io.BytesIO(archive.read(f"study/{name}/f{h}_{s}.npz")), allow_pickle=False) as f:
                    return dict(f)

            src = arrays("track")
            x = arrays("swaps")
            ref = arrays("pred")
            np.testing.assert_array_equal(src["P"], ref["BP"])
            det = arrays("route")
            np.testing.assert_array_equal(det["L"], ref["BS"])
            np.testing.assert_array_equal(det["D"], arrays("ablate")["Dynamic"])
            arms = {"PP": src["P"], "DD": det["D"], "DP": det["D_P"], "LL": det["L"], "LP": det["L_P"]}
            for i in range(3):
                np.testing.assert_array_equal(src[f"X{i}"], x[f"B{i}"])
                arms.update({f"XX{i}": src[f"X{i}"], f"XP{i}": src[f"X{i}_P"], f"PX{i}": src[f"P_X{i}"]})
            for arm, z in arms.items():
                stacks.setdefault(arm, []).append(z)
                for row in score(z, sub.y.to_numpy(), sub.person.to_numpy()):
                    data.append(dict(seed=s, h=h, arm=arm[:2], **row))
        aggregate.extend(seed_metrics(stacks, sub, h))
    t = pd.DataFrame(data).groupby(["person", "h", "seed", "arm"]).mean().unstack("arm")
    u = pd.DataFrame(aggregate).groupby(["person", "h", "arm"]).mean().unstack("arm")
    return split(t), split(u)


def split(t):
    effect = {}
    for metric in t.columns.levels[0]:
        a = t[metric]
        head = ((a.PP - a.PX) + (a.XP - a.XX)) / 2
        path = ((a.PP - a.XP) + (a.PX - a.XX)) / 2
        np.testing.assert_allclose(head + path, a.PP - a.XX, atol=1e-10)
        effect[metric] = pd.DataFrame(
            {
                "head": head,
                "trajectory": path,
                "total": a.PP - a.XX,
                "head_given_X": a.XP - a.XX,
                "path_vs_X": a.PP - a.XP,
                "head_given_D": a.DP - a.DD,
                "path_vs_D": a.PP - a.DP,
                "net_vs_D": a.PP - a.DD,
                "head_given_L": a.LP - a.LL,
                "path_vs_L": a.PP - a.LP,
                "net_vs_L": a.PP - a.LL,
            }
        )

    return effect


def summarize(effect):
    rng = np.random.default_rng(241224)
    up = rng.multinomial(24, np.ones(24) / 24, 25000) / 24
    sp = rng.multinomial(6, np.ones(6) / 6, 25000) / 6
    out = []
    for metric, table in effect.items():
        for term, v in table.items():
            y = v.unstack("seed").to_numpy()
            m = y.mean(1)
            lo, hi = np.quantile(((up @ y) * sp).sum(1), [0.025, 0.975])
            out.append(
                dict(
                    metric=metric,
                    term=term,
                    delta=y.mean(),
                    lo=lo,
                    hi=hi,
                    pos=(m > 1e-9).sum(),
                    neg=(m < -1e-9).sum(),
                    folds_pos=(v.groupby(level="h").mean() > 1e-9).sum(),
                    seeds_pos=(y.mean(0) > 1e-9).sum(),
                )
            )
    return pd.DataFrame(out)


def sources():
    root = R / "sources"
    labels = ["down", "up", "walk", "run", "stand", "sit"]
    groups = {
        "KU": {"run": ["run"], "stand": ["stand"], "rest_dynamic": labels[:3], "rest_static": ["sit"]},
        "MOT": {"walk": ["walk"], "stairs": labels[:2], "rest_dynamic": ["run"], "rest_static": labels[4:]},
    }
    tab = pd.read_csv(root / "effects.csv").pivot(index=["panel", "source"], columns="outcome", values="mean")
    edges = pd.read_csv(root / "edges.csv")
    rows = []
    for ds, blocks in groups.items():
        q = pd.read_csv(root / f"{ds}_energy.csv").groupby("bit")[["mass", "fraction"]].mean()
        for j, (name, act) in enumerate(blocks.items()):
            x = tab.loc[(ds, name), labels + ["macro"]]
            g = edges[(edges.panel == ds) & (edges.source == name)]
            a = g.groupby("true").f1_points.sum() / 6
            np.testing.assert_allclose(a.sum(), x.macro, atol=1e-9)
            rows.append(
                dict(
                    panel=ds,
                    source="+".join(act),
                    **q.loc[2**j].to_dict(),
                    **x.to_dict(),
                    same_truth=a.loc[act].sum(),
                    other_truth=a.drop(act).sum(),
                )
            )
        np.testing.assert_allclose(tab.loc[ds].loc[list(blocks)].sum(), tab.loc[(ds, "total")], atol=1e-9)
    return pd.DataFrame(rows)


def local_contexts():
    # Natural mask bits 1/2/4/8: walk, stairs, jog, sit+stand. Only the last bit changes.
    d = pd.read_csv(K / "selection/results/MOT/evaluation.csv.gz")
    rows = []
    root = R / "sources"
    with np.load(R.parent / "MOT.npz") as full, np.load(R.parent / "pairing/MOT.npz") as alt, np.load(
        root / "MOT.npz"
    ) as first, np.load(root / "MOT_refined.npz") as second:
        for h, sub in d.groupby("fold"):
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                for j in (1, 2, 3):
                    name = stem + f"swap{j}"
                    arms = [
                        alt[name].argmax(1),
                        *[first[name + f"_{i}"].argmax(1) for i in range(1, 4)],
                        *[second[name + f"_{i}"] for i in range(4, 12)],
                        *[first[name + f"_{i}"].argmax(1) for i in range(4, 7)],
                        full[stem + "P2"].argmax(1),
                    ]
                    for u, ix in sub.groupby("person").indices.items():
                        y = sub.y.to_numpy()[ix]
                        v = np.array([[f1(y, a[ix], 6), 100 * (a[ix][y == 2] < 2).mean()] for a in arms])
                        for mask, (delta, rate) in enumerate(v[8:] - v[:8]):
                            rows.append((u, mask, delta, rate))
    return (
        pd.DataFrame(rows, columns=["person", "mask", "macro", "walkstairs"])
        .groupby(["person", "mask"])
        .mean()
    )


def ku_errors():
    d = pd.read_csv(K / "selection/results/KU/evaluation.csv.gz")
    rows = []
    with np.load(R.parent / "KU.npz") as six, np.load(R.parent / "pairing/sensors/KU.npz") as three:
        for h, sub in d.groupby("fold"):

            def pred(z, tag):
                return np.stack([z[f"fold{h}_{s}_{tag}"].argmax(1) for s in SEEDS])

            a, b = pred(three, "orig"), pred(six, "P2")
            for u, ix in sub.groupby("person").indices.items():
                y = sub.y.to_numpy()[ix]

                def run(z):
                    return np.mean(
                        200 * ((z[:, ix] == 3) & (y == 3)).sum(1) / ((z[:, ix] == 3).sum(1) + (y == 3).sum())
                    )

                other = ix[y != 3]
                fixed = (a[:, other] == 3) & (b[:, other] != 3)
                added = (a[:, other] != 3) & (b[:, other] == 3)
                rows.append(
                    dict(
                        person=u,
                        n=len(other),
                        run_F1=run(b) - run(a),
                        removed=100 * fixed.mean(),
                        added=100 * added.mean(),
                        repeated_removed=(fixed.sum(0) >= 2).sum(),
                        repeated_added=(added.sum(0) >= 2).sum(),
                    )
                )
    tab = pd.DataFrame(rows)
    tab["net"] = tab.removed - tab.added
    return tab


def screen():
    # For a given fit, two different validation cohorts get the same 16 trained models.
    sys.path.insert(0, str(R))
    from gates import plan

    data = pd.read_csv(R / "inner.csv.gz")
    same = count = 0
    for (ds, a, b, seed), g in data.groupby(["panel", "a", "b", "seed"]):
        k = 5 if ds == "WISDM" else 6
        x = plan(k, 20 + 10 * a + b, seed).astype(int)
        if k == 6:
            prod = np.stack([x[:, i] * x[:, j] for i in range(15) for j in range(i)])
            assert ((abs(prod @ x) == 16).sum(0) == 7).all()
        scores = g.groupby("v")[[str(i) for i in range(16)]].mean().to_numpy()
        v1, v2 = scores @ x / 8
        count += len(v1)
        same += (v1 * v2 > 0).sum()
    idx = ["panel", "h"]
    agg = pd.read_csv(R / "gates.csv").groupby(idx).effect.sum()
    d = pd.read_csv(R / "decisions.csv").set_index(idx)
    ref = d.inner_P2_LS10
    z = pd.read_csv(R / "people.csv.gz").groupby(["panel", "person", "arm"]).F1.mean().unstack()
    print(
        "Matched signs",
        same,
        count,
        "inner endpoint MAE and zero",
        abs(agg - ref).mean(),
        abs(ref).mean(),
        "outer r",
        d.inner_additive.corr(d.vs_LS10),
        "wins over three",
        (z.Rel > z[["LS10", "Rotate", "Dose"]].max(1) + 1e-9).sum(),
    )


def main():
    out = HERE
    screen()
    ku = ku_errors()
    top = ku.nlargest(2, "net")
    print(
        "KU non-run",
        ku.n.sum(),
        "net removed pp",
        ku.net.mean(),
        "top two share",
        top.net.sum() / ku.net.sum(),
        "repeated",
        ku.repeated_removed.sum(),
        top.repeated_removed.sum(),
    )
    print("KU remainder", ku.drop(top.index)[["run_F1", "net"]].mean().to_dict())
    print("KU lowest F1 after dropping any two", ku.drop(ku.nlargest(2, "run_F1").index).run_F1.mean())
    matrix = sources()
    ctx = local_contexts()
    print("MOT eight contexts", ctx.groupby(level="mask").mean().round(5))
    print("MOT all eight up", (ctx.walkstairs.unstack() > 1e-9).all(axis=1).sum())
    with zipfile.ZipFile(sys.argv[1]) as archive:
        effect, aggregate = paths(archive)
        external = pd.read_csv(archive.open("study/track_contrasts.csv")).set_index(["metric", "key"])
        for metric in ["F1", "walkstairs", "NLL"]:
            a = effect[metric].groupby(level="person").mean()
            for col, key in [("head", "head"), ("trajectory", "path"), ("total", "total")]:
                np.testing.assert_allclose(a[col].mean(), external.loc[(metric, key), "delta"], atol=1e-9)
        shifts = pd.read_csv(archive.open("study/swap_check.csv"))
        ratio = shifts.filter(regex="A._shift").to_numpy() / shifts.filter(regex="B._shift").to_numpy()
        assert ratio.shape == (24, 3)
        print("A/B paired squared change, mean of ratios", ratio.mean())
        raw = pd.read_csv(archive.open("study/contrasts.csv"))
        print(
            raw.loc[
                raw.key.isin(["BP-Bx", "A-Ax", "pair_prior"]) & raw.metric.isin(["F1", "walkstairs"]),
                ["metric", "key", "delta", "lo", "hi"],
            ]
        )
    np.testing.assert_allclose(
        effect["NLL"], effect["between"] + effect["dynamic"] + effect["static"], atol=1e-10
    )
    np.testing.assert_allclose(
        effect["calibrated"], effect["cal_between"] + effect["cal_dynamic"] + effect["cal_static"], atol=1e-10
    )
    for metric in ["NLL", "dynamic"]:
        np.testing.assert_allclose(
            aggregate[metric], effect[metric].groupby(level=["person", "h"]).mean(), atol=1e-10
        )
    for metric, table in effect.items():
        for tag in "DL":
            np.testing.assert_allclose(
                table["head_given_" + tag] + table["path_vs_" + tag], table["net_vs_" + tag], atol=1e-10
            )
    for metric in ["F1", "walkstairs", "NLL", "calibrated"]:
        a = effect[metric].groupby(level="person").mean() * (1 if metric == "F1" else -1)
        print(metric, "head improves and path worsens", ((a["head"] > 1e-9) & (a.trajectory < -1e-9)).sum())
    matrix.to_csv(out / "cross_action.csv", index=False)
    summarize(effect).to_csv(out / "paths.csv", index=False)
    pd.DataFrame({m: v.mean() for m, v in aggregate.items()}).rename_axis("term").to_csv(
        out / "dispersion.csv"
    )


if __name__ == "__main__":
    main()
