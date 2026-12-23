"""Score frozen paired students on CPU. Positive rates use all windows of each person."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M = HERE.parent
K = M.parent
sys.path.insert(0, str(K / "review_48511f8"))
import check as ref

TREE = ("MOT", "WISDM", "KU", "AICOS")
DEEP = ("strong", "deep")
STUDENTS = ("Safe", "Scale", "Pair")
SEEDS = ref.SEEDS


def panel_data(panel):
    ds = {"strong": "MOT", "deep": "WISDM"}.get(panel, panel)
    if ds == "AICOS":
        src = K / "independent_20261222/results"
        df = pd.read_csv(src / "evaluation.csv")
        anchors = (
            pd.read_csv(src / "scores.csv")
            .query("pool=='test' and step==600")
            .replace({"arm": {"PG": "P"}})
        )
        z = {}
    else:
        df = ref.windows(ds)
        anchors = pd.read_csv(M / "factorial/results/scores.csv.gz").query(
            "panel==@panel and regime=='original'"
        )
        z = {a: b for a, b in ref.predictions(df, panel).items() if a in ["P", "E", "CE"]}
    with np.load(HERE / (panel + ".npz")) as files:
        for a in (["CE", "E", "P"] if ds == "AICOS" else []) + ["Safe", "Scale"]:
            z[a] = np.full((6, len(df), df.y.nunique()), np.nan)
            for i, s in enumerate(SEEDS):
                for h in range(4):
                    z[a][i, df.fold == h] = files[f"fold{h}_{s}_{a}"]
    assert all(np.isfinite(a).all() for a in z.values())
    pred = {a: x.argmax(2) for a, x in z.items()}
    summed = z["E"] + z["P"]

    def score(a):
        return np.take_along_axis(summed, pred[a][:, :, None], axis=2)[:, :, 0]

    pred["Pair"] = np.where(score("E") > score("P"), pred["E"], pred["P"])
    f1 = {}
    for a, x in pred.items():
        rows = []
        for ix in df.groupby("person").indices.values():
            y = np.eye(df.y.nunique())[df.y.values[ix]]
            p = np.eye(y.shape[1])[x[:, ix]]
            rows.append(200 * ((p * y).sum(1) / (p.sum(1) + y.sum(0))).mean(1))
        f1[a] = np.stack(rows)
        if a in ["CE", "P", "E"]:
            old = anchors[anchors.arm == a].pivot(index="person", columns="seed", values="F1")
            np.testing.assert_allclose(f1[a], old[SEEDS], atol=1e-7)
    return df, pred, f1


def paired_events(df, pred, base, arm):
    y = df.y.values
    b, e, x = (pred[a] == y for a in [base, "E", arm])
    fixes = ~b & e
    harms = b & ~e
    events = dict(
        fixes=fixes,
        harms=harms,
        kept=fixes & x,
        saved=harms & x,
        extra_fix=~b & ~e & x,
        extra_harm=b & e & ~x,
        corrected=~b & x,
        damaged=b & ~x,
    )
    assert np.array_equal(events["kept"] | events["extra_fix"], events["corrected"])
    assert np.array_equal((harms & ~x) | events["extra_harm"], events["damaged"])
    if base == "P" and arm == "Pair":
        assert not (events["extra_fix"] | events["extra_harm"]).any()
    return events


def estimates(df, pred, f1, panel, counts, records):
    result = {}
    folds = df.groupby("person").fold.first()
    for base in ["P", "CE"]:
        for arm in (*STUDENTS, "P"):
            if arm == base:
                continue
            events = paired_events(df, pred, base, arm)
            vals = {a: 100 * ref.group(df, x) for a, x in events.items()}
            for a in ["E", "P", "CE", "Scale"]:
                vals["vs_" + a] = f1[arm] - f1[a]
            vals["F1"] = f1[arm]
            vals["fix_change"] = vals["corrected"] - vals["fixes"]
            vals["harm_avoided"] = vals["harms"] - vals["damaged"]
            vals["net_change"] = vals["fix_change"] + vals["harm_avoided"]
            np.testing.assert_allclose(
                vals["net_change"],
                100 * ref.group(df, (pred[arm] == df.y.values) * 1.0 - (pred["E"] == df.y.values)),
                atol=1e-9,
            )
            result[base, arm] = vals
            counts.append(
                dict(
                    panel=panel,
                    base=base,
                    arm=arm,
                    window_seeds=pred["E"].size,
                    **{a: int(x.sum()) for a, x in events.items()},
                )
            )
            records.append(
                pd.DataFrame(
                    dict(
                        panel=panel,
                        base=base,
                        arm=arm,
                        person=np.repeat(folds.index, 6),
                        fold=np.repeat(folds.values, 6),
                        seed=np.tile(SEEDS, len(folds)),
                        **{a: v.ravel() for a, v in vals.items()},
                    )
                )
            )
    return result, folds


def weight_draw(rng, n):
    return rng.multinomial(n, np.ones(n) / n, size=25000) / n


def summarize(allpanels, groups):
    rng = np.random.default_rng(20261223)
    rows = []
    for label, names in groups:
        # Paired subjects within each dataset, common paired seed draw across folds.
        weights = {}
        for p in names:
            weights[p] = weight_draw(rng, len(allpanels[p][1])), weight_draw(rng, 6)
        for base, arm in allpanels[names[0]][0]:
            means, boots = {}, {}
            for p in names:
                vals, folds = allpanels[p]
                users, seeds = weights[p]
                for key, v in vals[base, arm].items():
                    means[key] = means.get(key, 0.0) + v.mean() / len(names)
                    boots[key] = boots.get(key, 0.0) + ((users @ v) * seeds).sum(1) / len(names)
            for obj in (means, boots):
                obj["retained"] = 100 * obj["kept"] / obj["fixes"]
                obj["harm_left"] = 100 * obj["damaged"] / obj["harms"]
                obj["selectivity"] = obj["retained"] - obj["harm_left"]
            for key in means:
                lo, hi = np.quantile(boots[key], [0.025, 0.975])
                row = dict(panel=label, base=base, arm=arm, metric=key, mean=means[key], lo=lo, hi=hi)
                if len(names) == 1 and key in vals[base, arm]:
                    v = vals[base, arm][key]
                    avg = v.mean(1)
                    row.update(
                        up=(avg > 1e-9).sum(),
                        down=(avg < -1e-9).sum(),
                        people=len(avg),
                        folds_up=(pd.Series(avg, index=folds.index).groupby(folds).mean() > 1e-9).sum(),
                        seeds_up=(v.mean(0) > 1e-9).sum(),
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def teacher_change():
    """Explain E-P under a change of teacher, including HARBox decisions."""
    ledger = pd.read_csv(M / "full_strength/people.csv.gz")
    rows = []
    for ds, panels in ref.PANELS.items():
        df = ref.windows(ds)
        y = df.y.values
        pairs = [ref.saved(df, p)[:2] for p in panels]
        both_right = (pairs[0][0] == y) & (pairs[1][0] == y)
        both_wrong = (pairs[0][0] != y) & (pairs[1][0] != y)
        for panel, (p, e) in zip(panels, pairs):
            val = []
            # Symmetric decomposition of F1 already used in review_48511f8.
            for ii in df.groupby("person").indices.values():
                t = np.eye(df.y.nunique())[y[ii]]
                a, b = (np.eye(t.shape[1])[x[:, ii]] for x in (p, e))
                n0, n1 = (t * x for x in (a, b))
                d0, d1 = (x.sum(1) + t.sum(0) for x in (a, b))
                gain = (n1 - n0) * (1 / d0 + 1 / d1)[:, None, :]
                cost = (b - a) * ((n0.sum(1) + n1.sum(1)) / (d0 * d1))[:, None, :]
                per_window = (gain - cost).sum(2) * (100 / t.shape[1])
                good, prior = e[:, ii] == y[ii], p[:, ii] == y[ii]
                val.append(
                    [(per_window * mask).sum(1) for mask in [good & ~prior, prior & ~good, ~good & ~prior]]
                )
            arr = np.array(val)
            sub = ledger[ledger.panel == panel]

            def score(a):
                return sub.pivot(index="person", columns="seed", values=a)[SEEDS].values

            np.testing.assert_allclose(arr.sum(1), score("E") - score("P"), atol=1e-7)
            rows.append(
                dict(
                    dataset=ds,
                    panel=panel,
                    **dict(zip(["fix", "harm", "swap"], arr.mean((0, 2)))),
                    total=arr.sum(1).mean(),
                    fixed=((p != y) & (e == y)).sum(),
                    harmed=((p == y) & (e != y)).sum(),
                    common_correct=both_right.sum(),
                    changed_wrong=(both_right & (e != y)).sum(),
                    common_wrong=both_wrong.sum(),
                    changed_right=(both_wrong & (e == y)).sum(),
                )
            )
    return pd.DataFrame(rows)


def main():
    panels = (*TREE, *DEEP)
    check = pd.read_csv(HERE / "training.csv")
    assert len(check) == len(panels) * 24 and check.replayed.all()
    assert not check.duplicated(["panel", "h", "seed"]).any()
    assert check.groupby("panel").eager.sum().eq(1).all()
    counts, records = [], []
    data = {p: estimates(*panel_data(p), p, counts, records) for p in panels}
    summary = summarize(data, [(p, [p]) for p in panels] + [("tree4", TREE), ("deep2", DEEP)])
    teacher_change().to_csv(HERE / "teachers.csv", index=False)
    pd.concat(records).to_csv(HERE / "people.csv.gz", index=False, float_format="%.10g")
    pd.DataFrame(counts).to_csv(HERE / "counts.csv", index=False)
    summary.to_csv(HERE / "estimates.csv", index=False, float_format="%.9g")
    print(
        summary.query("base=='P' and metric in ('retained','harm_left','vs_E','vs_Scale','vs_P','vs_CE')")
        .pivot(index=["arm", "panel"], columns="metric", values="mean")
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
