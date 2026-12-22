"""Person-weighted, action-specific trajectory summaries. No checkpoint selection."""
from learning import CURVES, RESULT, LABELS, DS, pd, np, SEEDS, FOLDS
from decisions import describe, INDEX
from common import ROOT

KEY = ["ds", "arm", "action"]
MET = ["recall", "precision", "F1", "NLL"] + ["to_" + x for x in LABELS]


def read(ds):
    t = pd.concat(
        [pd.read_csv(CURVES / ds / f"fold{h}_{s}.csv.gz") for h in FOLDS for s in SEEDS], ignore_index=True
    )
    expected = {"KU": 18, "MOT": 24, "WISDM": 48}[ds]
    assert t.person.nunique() == expected and np.isfinite(t[MET]).all().all()
    assert not t.duplicated(KEY + INDEX + ["step", "split"]).any()
    old = pd.read_csv(ROOT / "action_review/results/recognition.csv")
    ref = old.query("ds==@ds and source=='common' and arm=='CE'").set_index("activity").recall
    ce = t.query("original and split=='held' and arm=='CE'").groupby("action").recall.mean()
    np.testing.assert_allclose(ce.loc[ref.index], ref, atol=1e-9, rtol=0)
    if ds == "WISDM":
        t = pd.concat([t, t[t.arm == "CE"].assign(arm="five")], ignore_index=True)
    five = t[t.arm == "five"]
    assert np.array_equal(five.original, five.step == 600)
    return t


def summarize(t):
    # Seen users were read only at the original stop and at 600. Earlier stops vary by fold.
    marks = t[t.step.isin([150, 300, 450, 600]) & ((t.split != "seen") | (t.step == 600))].copy()
    marks["point"] = marks.step.astype(str)
    people = pd.concat([marks, t[t.original].assign(point="original")], ignore_index=True)
    key = KEY + ["point", "split"]
    by = people.groupby(key + ["person", "seed"])[MET].mean()
    counts = by.groupby(level=key).size()
    for ds, g in counts.groupby(level="ds"):
        assert g.eq(t[t.ds == ds].person.nunique() * len(SEEDS)).all()
    held = (
        people[people.split == "held"].drop(columns="split").set_index(KEY + ["point"] + INDEX).sort_index()
    )
    levels = by.groupby(level=key).mean()
    levels.to_csv(RESULT / "trajectories.csv")
    bias = pd.concat([pd.read_csv(CURVES / ds / "signal.csv").assign(ds=ds) for ds in DS])
    bias.groupby(["ds", "action"]).bias.agg(["mean", "median", "min", "max"]).to_csv(RESULT / "bias.csv")
    patient = by.groupby(level=key + ["person"]).mean()
    patient.to_csv(RESULT / "subject_curves.csv.gz")
    summary, changes = [], []
    for key0, g in held.groupby(level=KEY):
        ds, arm, action = key0
        tags = dict(zip(KEY, key0))
        early, end, late, orig = [g.xs(k, level="point")[MET] for k in ("300", "600", "450", "original")]
        # Training people are seen in three fits. Average those three before any group comparison.
        train = by.loc[(*key0, slice(None), "train"), :].droplevel(KEY + ["split"]).sort_index()

        def diff(point):
            return train.xs("600", level="point") - train.xs(point, level="point")

        data = end.droplevel(KEY)
        for start, base in [("300", early), ("450", late)]:
            delta = data - base.droplevel(KEY)
            delta_t = diff(start)
            for metric in ("recall", "F1", "NLL"):
                val = delta[metric]
                row = describe(val, **tags, start=start, metric=metric)
                row.update(train=delta_t[metric].mean())
                changes.append(row)
        people_per = patient.loc[key0]
        train600 = people_per.xs(("600", "train"), level=["point", "split"])
        eval600 = people_per.xs(("600", "held"), level=["point", "split"])
        seen600 = people_per.xs(("600", "seen"), level=["point", "split"])
        d = describe(data.recall, **tags)
        loss_change = (end.NLL - early.NLL).groupby("person").mean()
        g = seen600.recall - eval600.recall
        d.update(
            worst_person=eval600.recall.idxmin(),
            lowest=eval600.recall.min(),
            largest_gap=g.max(),
            gap_median=g.median(),
            under_half=(eval600.recall < 50).sum(),
            omitted_high=(loss_change.sum() - loss_change.max()) / (len(loss_change) - 1),
            omitted_low=(loss_change.sum() - loss_change.min()) / (len(loss_change) - 1),
        )
        d.update(
            median=eval600.recall.median(),
            p10=eval600.recall.quantile(0.1),
            p90=eval600.recall.quantile(0.9),
            train=train600.recall.mean(),
            seen=seen600.recall.mean(),
            precision=eval600.precision.mean(),
            F1=eval600.F1.mean(),
            NLL=eval600.NLL.mean(),
            old=orig.recall.mean(),
            nll300=early.NLL.mean(),
            recall300=early.recall.mean(),
            loss_rise=((end.NLL - early.NLL).groupby("person").mean() > 0).sum(),
        )
        if action in LABELS:
            others = [a for a in LABELS if a != action]
            errors = eval600[["to_" + a for a in others]].mean()
            d.update(mistake=errors.idxmax()[3:], rate=errors.max())
        summary.append(d)
    sm = pd.DataFrame(summary)
    sm.to_csv(RESULT / "actions.csv", index=False)
    delta = pd.DataFrame(changes)
    delta.to_csv(RESULT / "late.csv", index=False)
    print(
        sm[sm.arm == "five"][
            ["ds", "action", "train", "seen", "mean", "F1", "recall300", "nll300", "NLL", "mistake", "rate"]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        delta.query("arm=='five' and start=='300' and metric=='NLL'")[
            ["ds", "action", "train", "mean", "low", "high", "folds_up", "seeds_up"]
        ]
        .round(4)
        .to_string(index=False)
    )
    checks = []
    for (ds, action), g in held.groupby(level=["ds", "action"]):
        if action not in ("stairs", "up", "down", "run", "walk"):
            continue
        g = g.droplevel(["ds", "action"]).sort_index()
        for teacher in ["tree", "deep"] if ds == "WISDM" else ["tree"]:
            prefix = "" if teacher == "tree" else "deep_"
            for pt in ["150", "300", "450", "600", "original"]:
                diff = g.loc[(prefix + "E", pt), MET] - g.loc[(prefix + "PG", pt), MET]
                for metric in ["to_run", "recall", "NLL"]:
                    checks.append(
                        describe(
                            diff[metric], ds=ds, teacher=teacher, action=action, point=pt, metric=metric
                        )
                    )
    check = pd.DataFrame(checks)
    check.to_csv(RESULT / "kd_steps.csv", index=False)
    print(
        check.query("action=='stairs' and metric=='to_run'")
        .pivot(index=["ds", "teacher"], columns="point", values="mean")
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    summarize(pd.concat([read(ds) for ds in DS], ignore_index=True))
