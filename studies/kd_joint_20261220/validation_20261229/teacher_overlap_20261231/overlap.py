"""Same-window source diagnostics for the 450-update student pilot."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
V = OUT.parent
CACHE = V / "runs" / "teacher_overlap_20261231"
AUDIT = V / "cloud_supervision_gait_20261231" / "independent_audit"
DATA = ["MOT", "AICOS", "WISDM", "KU"]
SEEDS = [36101, 36102]
ARMS = ["CE", "LS10", "P3", "P6", "M3", "M6", "S3a", "S6a"]
KEY = ["ds", "person", "seed", "act"]


def collect(z, ds):
    t = pd.read_csv(BytesIO(z.read(f"gait/{ds}_arrow.csv.gz")), compression="gzip")
    assert t.row.is_unique and set(t.fold) == {1, 2, 3} and t.groupby("person").fold.nunique().max() == 1
    frames = []
    for h, g in t.groupby("fold"):
        with np.load(CACHE / f"{ds}_{h}.npz", allow_pickle=False) as file:
            for col in ["row", "y", "person"]:
                np.testing.assert_array_equal(file[col], g[col])
            a, b = file["t3"], file["t6"]
            full3, full6 = file["full3"], file["full6"]
            ok = file["pass3"] & file["pass6"]
        assert a.shape == b.shape == (3, len(g), t.y.nunique()) and ok.any()
        print(ds, h, "matched subfolds", ok.sum())
        truth = g.y.to_numpy()
        names = dict(zip(g.act, g.y))
        # Paired forest outcomes averaged after scoring. Never count models as extra people.
        for seed in SEEDS:
            q = g[["person", "fold", "y", "act", "row", "device"]].copy().assign(ds=ds, seed=seed)
            for rival in names:
                k = names[rival]

                def binary(p):
                    return np.sign(p[:, np.arange(len(g)), truth] - p[:, :, k]).mean(0) / 2

                q["pair_" + rival] = binary(b) - binary(a)
            for arm in ARMS:
                with np.load(
                    BytesIO(z.read(f"gait/predictions/{ds}_{h}_{seed}_{arm}.npz")), allow_pickle=False
                ) as file:
                    logits = file["z"][0]
                assert logits.shape == a.shape[1:] and np.isfinite(logits).all()
                q[arm] = logits.argmax(1)
                if arm == "P3":
                    for i in range(logits.shape[1]):
                        q[f"z{i}"] = logits[:, i]
            for mode, x, y in [
                ("all", a, b),
                ("matched", a[ok], b[ok]),
                ("ensemble", a.mean(0, keepdims=True), b.mean(0, keepdims=True)),
                ("full_train", full3, full6),
            ]:
                pre = x.argmax(2) == truth
                post = y.argmax(2) == truth
                # On an initially correct teacher window only damage is possible, and
                # on an initially wrong one only correction. Match those opportunities.
                residual = []
                for low, high in zip(pre, post):
                    status = pd.Series(high.astype(float) - low, index=q.index)
                    residual.append(status - status.groupby([q.person, q.act, low]).transform("mean"))
                residual = np.stack(residual)
                frames.append(
                    q.assign(
                        mode=mode,
                        teacher3=pre.mean(0),
                        teacher6=post.mean(0),
                        fix_adj=(residual * (~pre)).mean(0),
                        harm_adj=(-residual * pre).mean(0),
                        fix=(~pre & post).mean(0),
                        harm=(pre & ~post).mean(0),
                    )
                )
    return pd.concat(frames, ignore_index=True)


def centered(x, q, keys):
    return x - x.groupby([q[c] for c in keys]).transform("mean")


def measure(q):
    # Group-preserving permutation expectations, computed exactly.
    base = KEY + ["mode"]
    d = q.fix - q.harm
    np.testing.assert_allclose(d, q.teacher6 - q.teacher3, atol=1e-12)
    r = q[base + ["teacher3", "teacher6", "fix", "harm"]].copy()
    r["net"] = d
    for arm in ARMS:
        r["acc_" + arm] = (q[arm] == q.y).astype(float)
    r["teacher6_minus_CE"] = q.teacher6 - r.acc_CE
    r["teacher6_minus_P3"] = q.teacher6 - r.acc_P3
    for arm in ["P3", "CE", "LS10"]:
        error = (q[arm] != q.y).astype(float)
        r["target_" + arm] = centered(d, q, base) * error
        r["opportunity_" + arm] = (q.fix_adj - q.harm_adj) * error
    r["opportunity_fix_P3"] = q.fix_adj * (q.P3 != q.y)
    r["opportunity_harm_P3"] = q.harm_adj * (q.P3 != q.y)
    r["target_P3_device"] = centered(d, q, base + ["device"]) * (q.P3 != q.y)
    r["fix_P3"] = q.fix * (q.P3 != q.y)
    r["harm_P3"] = q.harm * (q.P3 != q.y)
    r["net_P3_wrong"] = d * (q.P3 != q.y)
    r["net_P3_right"] = d * (q.P3 == q.y)
    for label, lo, hi in [("P", "P3", "P6"), ("M", "M3", "M6"), ("Sa", "S3a", "S6a")]:
        gain = ((q[lo] != q.y) & (q[hi] == q.y)).astype(float)
        loss = ((q[lo] == q.y) & (q[hi] != q.y)).astype(float)
        r[label + "_net"] = gain - loss
        r[label + "_fix"] = gain
        r[label + "_harm"] = loss
        # Hold each student's initial prediction (including the particular rival) fixed.
        r[label + "_joint_fix"] = gain * q.fix
        r[label + "_joint_harm"] = loss * q.harm
        r[label + "_excess_fix"] = gain * centered(q.fix, q, base + [lo])
        r[label + "_excess_harm"] = loss * centered(q.harm, q, base + [lo])
        r[label + "_on_fixed"] = (gain - loss) * q.fix
        r[label + "_on_broken"] = (gain - loss) * q.harm
        r[label + "_on_other"] = (gain - loss) * (1 - q.fix - q.harm)
    r["Sa_vs_P_interaction"] = r.Sa_net - r.P_net
    return r.groupby(base, observed=True).mean()


def check_dot(z, t):
    ref = pd.read_csv(AUDIT / "recomputed_summary.csv")
    pr = pd.read_csv(BytesIO(z.read("gait/probe_predictions.csv.gz")), compression="gzip")
    u = t[t["mode"] == "all"]
    # Validate the published score ordering, including the two-class vs full-class mismatch.
    gaps = []
    for ds, g in u.groupby("ds"):
        names = dict(zip(g.act, g.y))
        for seed, v in g.groupby("seed"):
            joined = pr[pr.ds == ds].merge(
                v, on=["ds", "person", "row", "fold", "device", "act"], validate="m:1"
            )
            assert len(joined) == (pr.ds == ds).sum()
            for pair, h in joined.groupby("pair"):
                a, b = pair.split("-")
                d = ((h.ADO_G >= 0.5) == (h.act == b)).astype(float) - (
                    (h.ADO >= 0.5) == (h.act == b)
                ).astype(float)
                obs = h.P3 != h.y
                pair_err = (h[f"z{names[b]}"] > h[f"z{names[a]}"]) != (h.act == b)
                tree = h["pair_" + b].where(h.act == a, h["pair_" + a])
                multi = h.fix - h.harm
                h = h.assign(
                    addG=d,
                    excess_full=centered(d, h, KEY) * obs,
                    excess_wrong=centered(d, h, KEY) * pair_err,
                    tree2=centered(tree, h, KEY) * obs,
                    tree_full=centered(multi, h, KEY) * obs,
                )
                gaps.append(
                    h.groupby(KEY)[["addG", "excess_full", "excess_wrong", "tree2", "tree_full"]]
                    .mean()
                    .reset_index()
                    .assign(pair=pair)
                )
    g = (
        pd.concat(gaps)
        .groupby(["ds", "pair", "person"])
        .mean(numeric_only=True)
        .groupby(["ds", "pair"])
        .mean()
        * 100
    )
    expected = ref[ref.measure == "addG"].set_index(["ds", "pair"])
    np.testing.assert_allclose(g.addG, expected.loc[g.index, "mean"], atol=1e-7)
    expected = ref[ref.measure == "excess_wrong"].set_index(["ds", "pair"])
    np.testing.assert_allclose(g.excess_wrong, expected.loc[g.index, "mean"], atol=1e-7)
    target = (
        pd.read_csv(AUDIT / "targeting_sensitivity.csv")
        .query("mode=='all' and measure=='net_full_excess'")
        .set_index(["ds", "pair"])
    )
    np.testing.assert_allclose(g.excess_full, target.loc[g.index, "mean"], atol=1e-7)
    # All targeting comparisons below hold P3 full-class errors fixed.
    gap = (
        pd.concat(gaps).groupby(["ds", "pair", "person"])[["excess_full", "tree2", "tree_full"]].mean()
        * 100
    )
    gap["tree2_minus_probe"] = gap.tree2 - gap.excess_full
    gap["full_minus_tree2"] = gap.tree_full - gap.tree2
    gap["full_minus_probe"] = gap.tree_full - gap.excess_full
    rng = np.random.default_rng(20261231)
    contrasts = []
    for (ds, pair), p in gap.groupby(["ds", "pair"]):
        boot = p.to_numpy()[rng.integers(len(p), size=(10000, len(p)))].mean(1)
        for col, m, (l, h) in zip(p.columns, p.mean(), np.quantile(boot, [0.025, 0.975], axis=0).T):
            contrasts.append([ds, pair, len(p), col, m, l, h])
    pd.DataFrame(contrasts, columns=["ds", "pair", "people", "metric", "mean", "lo", "hi"]).to_csv(
        OUT / "probe_vs_tree.csv", index=False, float_format="%.8g"
    )
    mot = u[u.ds == "MOT"]
    diffs = []
    for (act, dest), val in (
        pd.read_csv(AUDIT / "mot_natural_destination_summary.csv")
        .set_index(["act", "destination"])
        .iterrows()
    ):
        part = mot[mot.act == act]
        k = mot[mot.act == dest].y.iloc[0]
        diff = (part.S6a == k).astype(float) - (part.S3a == k).astype(float)
        diffs.append(100 * diff.groupby([part.person, part.seed]).mean().mean() - val["mean"])
    assert np.max(np.abs(diffs)) < 1e-8
    rows = []
    for (ds, person, seed), g in u[u.ds != "KU"].groupby(["ds", "person", "seed"]):
        k = g.y.nunique()

        def f1(arm):
            m = np.bincount(g.y * k + g[arm], minlength=k * k).reshape(k, k)
            return (200 * m.diagonal() / (m.sum(0) + m.sum(1))).mean()

        rows.append((ds, person, seed, f1("S6a") - f1("P6") - f1("S3a") + f1("P3")))
    effect = (
        pd.DataFrame(rows, columns=["ds", "person", "seed", "interaction"])
        .groupby("ds")
        .interaction.mean()
        .mean()
    )
    np.testing.assert_allclose(
        effect, ref.query("ds=='main3' and measure=='interaction'")["mean"].item(), atol=1e-7
    )
    print("Checked both probe definitions, MOT destinations and macro F1 interaction", effect)


def summarize(r):
    rng = np.random.default_rng(20261231)
    rows = []
    for mode, vals in r.groupby(level="mode"):
        parts = {}
        for ds, block in vals.groupby(level="ds"):
            actions = block.index.unique("act")
            scopes = {
                "all_actions": list(actions),
                "gait": [c for c in actions if c in ("walk", "up", "down", "stairs")],
            }
            scopes.update({act: [act] for act in scopes["gait"]})
            if "up" in actions:
                scopes.update(
                    {"walk-up": ["walk", "up"], "walk-down": ["walk", "down"], "up-down": ["up", "down"]}
                )
            for name, acts in scopes.items():
                x = block[block.index.get_level_values("act").isin(acts)]
                byseed = x.groupby(["person", "seed"]).mean()
                assert len(x) == len(byseed) * len(acts) and byseed.index.is_unique
                parts[ds, name] = byseed
            if "up" in actions:
                parts[ds, "walk-up_minus_walk-down"] = parts[ds, "walk-up"] - parts[ds, "walk-down"]
        stats = {}
        for (ds, name), p in parts.items():
            value = p.groupby("person").mean().to_numpy()
            n = len(value)
            weights = rng.multinomial(n, np.full(n, 1 / n), size=10000) / n
            stats[ds, name] = (n, p.groupby("seed").mean().to_numpy(), weights @ value)
        for name in ("all_actions", "gait"):
            blocks = [stats[d, name] for d in DATA[:3]]
            stats["main3", name] = (
                sum(b[0] for b in blocks),
                np.mean([b[1] for b in blocks], 0),
                np.mean([b[2] for b in blocks], 0),
            )
        for (ds, name), (n, seed_avg, draws) in stats.items():
            lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
            for metric, mu, l, h, s1, s2 in zip(r.columns, seed_avg.mean(0), lo, hi, *seed_avg):
                rows.append([mode, ds, name, n, metric, 100 * mu, 100 * l, 100 * h, 100 * s1, 100 * s2])
    return pd.DataFrame(
        rows, columns=["mode", "ds", "scope", "n", "metric", "mean", "lo", "hi", "seed36101", "seed36102"]
    )


if __name__ == "__main__":
    with ZipFile(Path.home() / "Downloads" / "HAR_Gait_23d3fcea.zip") as z:
        t = pd.concat([collect(z, ds) for ds in DATA], ignore_index=True)
        assert len(t) == 31024 * 2 * 4 and not t.duplicated(["ds", "seed", "mode", "row"]).any()
        check_dot(z, t)
    r = measure(t)
    for a in ["P", "M", "Sa"]:
        np.testing.assert_allclose(
            r[a + "_net"], r[a + "_on_fixed"] + r[a + "_on_broken"] + r[a + "_on_other"], atol=1e-12
        )
    out = summarize(r)
    assert np.isfinite(out["mean"]).all()
    out.to_csv(OUT / "overlap.csv", index=False, float_format="%.8g")
    print(out.query("ds=='main3' and mode=='all' and scope=='gait'").round(3).to_string(index=False))
