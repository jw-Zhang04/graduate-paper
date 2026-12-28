"""Diagnostics for frozen GPU outputs. No training or tuning. All personal data stay local."""
from pathlib import Path
import sys
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
C = HERE.parent / "review_20261227/comparison"
FAIR = HERE.parent / "journal_20261226/fair_kd"
sys.path.insert(0, str(FAIR))
from score import LABELS, SEEDS, manifest, weights, metrics

INDEX = ["ds", "h", "person", "seed"]
OUT = HERE / "results"


def summarize(d):
    """Input indexed by dataset, fold, person, seed. Return subject-paired descriptive ranges."""
    assert d.index.names == INDEX and d.index.is_unique and d.notna().all().all()
    assert d.groupby(INDEX[:3]).size().eq(6).all()
    by = d.groupby("ds").mean()
    people = d.groupby(["ds", "person"]).mean()
    folds = d.groupby(["ds", "h"]).mean()
    seeds = d.groupby(["ds", "seed"]).mean().groupby("seed").mean()
    draws = []
    for ds, g in d.groupby("ds"):
        counts = g.groupby("h").size().to_numpy() / 6
        cell = g.groupby(["h", "seed"]).mean()
        assert cell.shape[0] == 24
        draws.append(weights(ds, counts) @ cell.to_numpy())
    lo, hi = np.quantile(np.mean(draws, axis=0), [0.025, 0.975], axis=0)
    omit = (by.sum() - by) / (len(by) - 1)
    t = by.T.assign(
        mean=by.mean(),
        lo=lo,
        hi=hi,
        n=len(people),
        up=(people > 1e-9).sum(),
        down=(people < -1e-9).sum(),
        folds_up=(folds > 1e-9).sum(),
        seeds_up=(seeds > 1e-9).sum(),
        omit_min=omit.min(),
        omit_max=omit.max(),
    )
    return t.rename_axis("metric").reset_index()


def f1(y, z, labels):
    p = z.argmax(1)
    v = metrics(y, z, p, p, labels)
    v["top2"] = 100 * ((z > z[np.arange(len(y)), y, None]).sum(1) < 2).mean()
    for k in list(v):
        if k not in [
            "F1",
            "acc",
            "top2",
            "NLL",
            "walk",
            "run",
            "sit",
            "stand",
            "stairs",
            "stairs_native",
        ]:
            del v[k]
    return v


def stairs(y, a, b, labels):
    # In this function a is the reference, b is Signal. Use all true stair windows.
    pair = np.sort([labels.index("down"), labels.index("up")])
    truth = np.isin(y, pair)
    assert truth.any() and (~truth).any()
    z = np.stack((a, b))
    p = z.argmax(2)
    gate = np.isin(p, pair)
    direction = pair[z[:, :, pair].argmax(2)]
    assert (direction[gate] == p[gate]).all()
    correct = (direction[:, truth] == y[truth]).astype(float)
    yes = gate[:, truth].astype(float)
    diff = lambda x: 100 * (x[1] - x[0]).mean()
    out = dict(
        forced=diff(correct),
        correct=diff(yes * correct),
        opposite=diff(yes * (1 - correct)),
        miss=-diff(yes),
        false_stair=diff(gate[:, ~truth].astype(float)),
        direction_correct=100 * ((correct[1] - correct[0]) * yes.mean(0)).mean(),
        detect_correct=100 * ((yes[1] - yes[0]) * correct.mean(0)).mean(),
        conditional_forced=diff((1 - yes) * correct),
        tie_rate=100 * (z[:, truth, pair[0]] == z[:, truth, pair[1]]).mean(),
    )
    for name, k in [("up", labels.index("up")), ("down", labels.index("down"))]:
        out[name] = diff(correct[:, y[truth] == k])
    out["balanced_direction"] = (out["up"] + out["down"]) / 2
    # One subject and one seed per call. Pairwise ranking ignores a fixed logit offset.
    positive = y[truth] == labels.index("up")
    margin = z[:, truth, labels.index("up")] - z[:, truth, labels.index("down")]
    ranks = rankdata(margin, axis=1)
    n = positive.sum()
    auc = (ranks[:, positive].sum(1) - n * (n + 1) / 2) / (n * (len(positive) - n))
    out["direction_auc"] = 100 * (auc[1] - auc[0])
    out["predict_up"] = diff((direction[:, truth] == labels.index("up")).astype(float))
    out["hidden_opposite"] = diff((1 - yes) * (1 - correct))
    np.testing.assert_allclose(
        [out["correct"], out["forced"], out["forced"]],
        [
            out["direction_correct"] + out["detect_correct"],
            out["correct"] + out["conditional_forced"],
            -out["opposite"] - out["hidden_opposite"],
        ],
        atol=1e-10,
    )
    # Replace decisions, never add logits of different models. Three symmetric F1 components:
    # on real stairs switch detection or direction, on all other windows switch false alarms.
    actual = y[truth, None] == pair
    base = actual.sum(0)
    false = np.stack([(v[~truth, None] == pair).sum(0) for v in p])
    cells = {}
    for g, d in product(range(2), repeat=2):
        pred = (direction[d, truth, None] == pair) & gate[g, truth, None]
        hits = (pred & actual).sum(0)
        for n in range(2):
            cells[g, d, n] = (200 * hits / (base + pred.sum(0) + false[n])).mean()
    out["native"] = cells[1, 1, 1] - cells[0, 0, 0]
    for i, key in enumerate(["detect_f1", "direction_f1", "false_f1"]):
        out[key] = sum(
            (cells[v[:i] + (1,) + v[i + 1 :]] - cells[v]) * (1 / 6 if sum(v) == 1 else 1 / 3)
            for v in cells
            if v[i] == 0
        )
    np.testing.assert_allclose(
        sum(out[k] for k in ["detect_f1", "direction_f1", "false_f1"]), out["native"], atol=1e-10
    )
    out["macro_contribution"] = out["native"] * 2 / len(labels)
    return out


def load_locked():
    scores, flows = [], []
    names = "CE KD Low DKD Mass Signal LS10 Shared P2".split()
    for ds, txt in LABELS.items():
        labels = txt.split()
        plan = (
            pd.read_csv(C / "locks" / f"{ds}_locked.csv").query("mode=='tuned'").set_index(["h", "arm"])
        )
        for h, ev in manifest(ds).groupby("h"):
            with np.load(C / "outer" / f"{ds}_{h}.npz", allow_pickle=False) as f:
                ext = C / "matched_mass" / f"Signal_{ds}_{h}.npz"
                data = {}
                if ext.exists():
                    with np.load(ext, allow_pickle=False) as extra:
                        data = dict(extra)
                for seed in SEEDS:
                    key = f"fold{h}_{seed}_"
                    z = {}
                    for arm in names:
                        opt = plan.loc[h, arm]
                        z[arm] = f[key + f"{opt.config}_{opt.steps}"].astype(float)
                    opt = plan.loc[h, "Signal"]
                    for arm, cfg in [("Mass", "Mass_0"), ("P2", opt.config.replace("Signal", "P2"))]:
                        k = key + f"{cfg}_{opt.steps}"
                        z[arm + "_S"] = (f[k] if k in f.files else data[f"{seed}_{arm}"]).astype(float)
                    for person, idx in ev.groupby("person").indices.items():
                        y = ev.y.values[idx]
                        ident = dict(ds=ds, h=h, person=person, seed=seed)
                        for arm in z:
                            scores.append(dict(**ident, arm=arm, **f1(y, z[arm][idx], labels)))
                        if ds == "WISDM":
                            continue
                        for arm in ["Mass", "Low", "KD", "Mass_S", "P2_S", "P2"]:
                            x = stairs(y, z[arm][idx], z["Signal"][idx], labels)
                            flows.append(dict(**ident, ref=arm, **x))
    scores = pd.DataFrame(scores).set_index(["arm", *INDEX]).sort_index()
    assert len(scores) == 112 * 6 * (len(names) + 2)
    flows = pd.DataFrame(flows).set_index(["ref", *INDEX]).sort_index()
    assert len(flows) == 64 * 6 * 6
    rows = []
    for ref in flows.index.unique("ref"):
        v = flows.loc[ref]
        target = (scores.loc["Signal"].stairs_native - scores.loc[ref].stairs_native).loc[v.index]
        np.testing.assert_allclose(target, v.native, atol=1e-10)
        rows.append(summarize(v).assign(ref=ref))
    pd.concat(rows).to_csv(OUT / "direction.csv", index=False)
    return scores


def person_risk(scores):
    f = scores.F1.unstack("arm")
    p = f.groupby(INDEX[:3]).mean()
    halves = [
        f.loc[f.index.get_level_values("seed").isin(seeds)].groupby(INDEX[:3]).mean()
        for seeds in [SEEDS[:3], SEEDS[3:]]
    ]
    rows = []
    for anchor in ["CE", "LS10"]:
        for ref in ["KD", "Low", "DKD", "Mass"]:
            for arm in ["Mass", "Signal"]:
                if ref == arm:
                    continue
                u = p[ref] - p[anchor]
                v = p[arm] - p[anchor]
                was = u < -1e-9
                now = v < -1e-9
                delta = v - u
                loss = (-u).clip(lower=0) - (-v).clip(lower=0)
                gain = v.clip(lower=0) - u.clip(lower=0)
                np.testing.assert_allclose(loss + gain, delta, atol=1e-10)
                np.testing.assert_allclose(2 * loss, delta + u.abs() - v.abs(), atol=1e-10)
                x = pd.DataFrame(
                    dict(
                        delta=delta,
                        loss_reduced=loss,
                        gain_added=gain,
                        ref_gap=(-u).clip(lower=0),
                        arm_gap=(-v).clip(lower=0),
                        ref_below=was,
                        arm_below=now,
                        recovered=was & ~now,
                        new_below=now & ~was,
                        stay_below=was & now,
                        reduced_while_below=delta * (was & now),
                        ref_low_component=delta * was,
                        ref_high_component=delta * ~was,
                    )
                )
                # Classify with one set of training seeds, measure the paired change on the other.
                for i, (train, test) in enumerate([halves, halves[::-1]]):
                    mask = train[ref] - train[anchor] < -1e-9
                    shift = test[arm] - test[ref]
                    x["cross_low_" + str(i)] = mask * shift
                    x["cross_high_" + str(i)] = (~mask) * shift
                x["cross_low"] = (x.cross_low_0 + x.cross_low_1) / 2
                x["cross_high"] = (x.cross_high_0 + x.cross_high_1) / 2
                np.testing.assert_allclose(x.cross_low + x.cross_high, delta, atol=1e-9)
                by = x.groupby("ds").mean()
                by.loc["All"] = by.mean()
                for ds, row in by.iterrows():
                    sub = x if ds == "All" else x.loc[ds]
                    counts = {
                        k + "_n": int(sub[k].sum())
                        for k in ["ref_below", "arm_below", "recovered", "new_below", "stay_below"]
                    }
                    rows.append(
                        dict(
                            ds=ds, anchor=anchor, ref=ref, arm=arm, n=len(sub), **counts, **row.to_dict()
                        )
                    )
    risk = pd.DataFrame(rows)
    risk.to_csv(OUT / "risk.csv", index=False)
    risk.query("anchor=='CE'").to_csv(OUT / "ce_risk.csv", index=False)

    # Resample paired seeds before clipping each person's gap; retain the same fold weights.
    arms = ["KD", "Low", "Mass", "Signal"]
    draws = []
    for ds, g in f.groupby("ds"):
        table = g.droplevel("ds").unstack("seed")
        h = table.index.get_level_values("h").to_numpy()
        counts = np.bincount(h)
        wm = weights(ds, counts).reshape(-1, 4, 6)
        persons = wm.sum(2)[:, h] / counts[h]
        v = {k: wm.sum(1) @ (table[k] - table.CE).to_numpy().T for k in arms}
        draws.append({k: np.sum(persons * np.maximum(-v[k], 0), axis=1) for k in arms})
    out = []
    for row in rows:
        if row["ds"] != "All" or row["anchor"] != "CE" or row["ref"] not in arms:
            continue
        changes = np.mean([q[row["ref"]] - q[row["arm"]] for q in draws], axis=0)
        lo, hi = np.quantile(changes, [0.025, 0.975])
        out.append(dict(arm=row["arm"], ref=row["ref"], loss_reduced=row["loss_reduced"], lo=lo, hi=hi))
    pd.DataFrame(out).to_csv(OUT / "gap_ranges.csv", index=False)


def benchmark(scores):
    """Descriptive best-in-column, never a rule for choosing the next training run."""
    src = pd.read_csv(C / "results/levels.csv").query("mode=='tuned' and ds!='All'")
    t = src.pivot(index="ds", columns="arm", values="F1").loc[list(LABELS)]
    same = scores.F1.groupby(["ds", "arm"]).mean().unstack()
    np.testing.assert_allclose(
        same.loc[t.index, ["KD", "Mass", "Signal"]], t[["KD", "Mass", "Signal"]], atol=1e-8, rtol=0
    )
    t["LS10"] = same.LS10
    kd = ["KD", "Low", "Temp1", "Raw50", "DKD", "DIST", "BT"]
    x = t[["CE", *kd, "LS10", "Mass", "Signal"]].copy()
    for name, pool in [("kd", kd), ("incl_smoothing", kd + ["CE", "LS10"])]:
        x[name + "_best"] = t[pool].idxmax(axis=1)
        x[name + "_level"] = t[pool].max(axis=1)
        for arm in ["Mass", "Signal"]:
            x[arm + "_vs_" + name] = x[arm] - x[name + "_level"]
    x.loc["All"] = x.mean(numeric_only=True)
    x.to_csv(OUT / "benchmark.csv")
    x[["CE", "Mass", "Signal", "kd_best", "kd_level", "Mass_vs_kd", "Signal_vs_kd"]].to_csv(
        OUT / "best_kd.csv"
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    scores = load_locked()
    benchmark(scores)
    person_risk(scores)
    pairs = []
    for name in ["Mass_S", "P2_S"]:
        x = pd.read_csv(C / "matched_mass/signal_people.csv").set_index(INDEX).sort_index()
        np.testing.assert_allclose(
            scores.loc[name].F1, x[name.split("_")[0] + "Match"], atol=1e-8, rtol=0
        )
    for left, right in [
        ("Mass", "LS10"),
        ("Signal", "LS10"),
        ("KD", "LS10"),
        ("Signal", "Mass"),
        ("Signal", "Low"),
        ("Mass", "Low"),
        ("Signal", "KD"),
        ("Mass", "KD"),
        ("Signal", "Mass_S"),
        ("Signal", "P2_S"),
        ("P2_S", "Mass_S"),
        ("Mass_S", "Mass"),
    ]:
        v = scores.loc[left] - scores.loc[right]
        v["equal_direction"] = (v.walk + v.run + v.sit + v.stand + v.stairs_native) / 5
        v["merged"] = (v.walk + v.run + v.sit + v.stand + v.stairs) / 5
        v["directional_stairs_only"] = (
            v.stairs_native.where(v.index.get_level_values("ds") != "WISDM", 0) / 3
        )
        v["wisdm_stairs_only"] = v.stairs_native.where(v.index.get_level_values("ds") == "WISDM", 0) / 5
        v["other_four"] = v.F1 - v.directional_stairs_only - v.wisdm_stairs_only
        pairs.append(summarize(v).assign(left=left, right=right))
    diagnostics = pd.concat(pairs)
    diagnostics.to_csv(OUT / "locked.csv", index=False)
    diagnostics.query("right!='LS10'").to_csv(OUT / "paired.csv", index=False)
    print("Scored", len(scores), "frozen subject results")
