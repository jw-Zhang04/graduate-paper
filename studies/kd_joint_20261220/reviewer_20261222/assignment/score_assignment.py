"""Audit paired fits, then average metrics over assignments, seeds and people, in that order."""
import json
from design import np, pd, sys, ce, ROOT, RESULT, DEEP, PANELS, FOLDS, SEEDS, steps, source, assign, scores
from scipy.special import log_softmax

sys.path.insert(0, str(ROOT / "stairs_control"))
from stair_effects import describe, INDEX

PAIRS = ("U-G", "V-G", "R-G", "V-R", "cpuU-cpuG")
METRICS = ["F1", "NLL", "accuracy", "walk", "stairs"]
OUTPUTS = ("levels", "contrasts", "changes", "reward", "response", "people", "quality", "actions")


def account(t, q, f, weights=None):
    y = t.y.to_numpy()
    w = ce.weights(t.person.to_numpy(), y, q["G"].shape[1]) if weights is None else weights
    w = w / w.sum()
    g = t.groupby(["person", "y"]).ngroup().to_numpy()

    counts = np.bincount(g, weights=w)[:, None]
    block = t.groupby(["fold", "y"]).ngroup().to_numpy()
    mass = np.bincount(block, weights=w)[:, None]
    rivals = np.arange(q["G"].shape[1]) != y[:, None]

    def group_mean(v):
        sums = np.zeros((len(counts), v.shape[1]))
        np.add.at(sums, g, w[:, None] * v)
        return (sums / counts)[g]

    def center(v):
        # B sees only between-person differences in relative competitor logits.
        v = rivals * (v - (v * rivals).sum(1, keepdims=True) / (v.shape[1] - 1))
        means = np.zeros((len(mass), v.shape[1]))
        np.add.at(means, block, w[:, None] * v)
        return v - (means / mass)[block]

    def length(v):
        return np.sqrt(w @ (v * v).sum(1))

    def norm(a):
        return a / a.sum(1, dtype=float, keepdims=True)

    def objective(z):
        return 0.5 * log_softmax(z, 1)[np.arange(len(y)), y], 2 * log_softmax(z / 2, 1)

    base = norm(q["G"])
    z0 = f["G_train"].astype(float)
    h0, s0 = objective(z0)
    for name, val in q.items():
        if name == "G":
            continue
        a = norm(val)
        z = f[name + "_train"].astype(float)
        h, s = objective(z)
        cost = w @ (h0 - h + ((s0 - s) * base).sum(1))
        gain = w @ (h - h0 + ((s - s0) * a).sum(1))
        d = a - base
        b = group_mean(d)
        u, m = center(b), center(group_mean(z - z0))
        target, movement = length(u), length(m)
        projected = w @ (u * m).sum(1)
        cosine = projected / (target * movement)
        between = w @ ((z - z0) * b).sum(1)
        within = w @ ((z - z0) * (d - b)).sum(1)
        np.testing.assert_allclose(gain, between + within - cost, atol=1e-10, rtol=0)
        # Row normalization can move the fixed true coordinate by float32 round-off.
        assert abs(between - projected) < 5e-8 and abs(cosine) <= 1.0
        yield (name, between, within, cost, gain, within - cost, int(gain > 0 and within - cost < 0),
               target, movement, cosine, projected / target**2, abs(between - projected))


def native(panel, h, s):
    key = f"fold{h}_{s}"
    if panel == "deep":
        with np.load(DEEP / "outer" / (key + ".npz")) as a:
            return {"cpu" + arm: a[arm + "50_600"] for arm in "GU"}
    with np.load(ROOT / "selection/results" / panel / key / "scores.npz") as a:
        return {"cpu" + arm: a[arm + "2"] for arm in "GU"}


def assess(panel):
    ds = PANELS[panel]
    old = ROOT / "selection/results" / ds
    data, test = [pd.read_csv(old / f"{part}.csv.gz") for part in ["train", "evaluation"]]
    rows, events, losses, records = [], [], [], []
    for h in FOLDS:
        train = data[data.fold != h].reset_index(drop=True)
        held = test[test.fold == h].reset_index(drop=True)
        t = source(panel, train, h)
        y = held.y.to_numpy()
        people = held.person.to_numpy()
        family = np.array([2, 2, 0, 1, 4, 3]) if ds != "WISDM" else np.arange(5)
        for seed in SEEDS:
            key = RESULT / panel / f"fold{h}_{seed}"
            meta = json.loads(key.with_suffix(".json").read_text())
            assert meta["held"] == h and meta["seed"] == seed and meta["panel"] == panel
            assert meta["step"] == steps(ds, h) and key.with_suffix(".pt").is_file()
            assert set(meta["train_people"]) == set(train.person)
            assert set(meta["test_people"]) == set(held.person) and set(train.person).isdisjoint(people)
            q, check, maps = assign(train, t, h, seed)
            assert list(q) == meta["models"]
            pd.testing.assert_frame_equal(
                pd.read_csv(key.with_suffix(".csv")), check, atol=1e-12, rtol=1e-10
            )
            pd.testing.assert_frame_equal(pd.read_csv(key.with_suffix(".map.csv")), maps)
            records.append(check.assign(panel=panel, h=h, seed=seed))
            with np.load(key.with_suffix(".npz")) as f:
                predictions = {a: f[a] for a in q}
                losses.extend((panel, h, seed, *line) for line in account(train, q, f))
            assignments = {}
            for draw, grp in maps.groupby("draw"):
                keymap = tuple(grp.donor)
                label = f"R{draw}"
                if keymap in assignments:
                    np.testing.assert_array_equal(predictions[label], predictions[assignments[keymap]])
                assignments[keymap] = label
            predictions.update(native(panel, h, seed))
            correct = {}
            for name, z in predictions.items():
                assert z.shape == (len(y), len(family)) and np.isfinite(z).all()
                pred = z.argmax(1)
                correct[name] = pred == y
                for u, n, f1, nll, acc in scores(z, y, people):

                    def recall(c):
                        return 100 * (family[pred[(people == u) & (family[y] == c)]] == c).mean()

                    rows.append((panel, h, u, seed, name, n, f1, nll, acc, recall(0), recall(2)))
            for name in q:
                if name == "G":
                    continue
                pairs = [(name, "G")]
                if name.startswith("R"):
                    pairs.append(("V", name))
                for a, b in pairs:
                    fixed = correct[a] & ~correct[b]
                    harmed = correct[b] & ~correct[a]
                    for u in np.unique(people):
                        j = people == u
                        events.append((panel, h, u, seed, a, b, j.sum(), fixed[j].sum(), harmed[j].sum()))
    cols = ["panel", *INDEX]
    table = pd.DataFrame(rows, columns=cols + ["name", "n"] + METRICS)
    ev = pd.DataFrame(events, columns=cols + ["first", "second", "n", "fixed", "harmed"])
    obj = pd.DataFrame(losses, columns="panel h seed name B W C gain no_B flip target movement cosine unit_B residual".split())
    assert not table.duplicated(cols + ["name"]).any()
    assert not ev.duplicated(cols + ["first", "second"]).any()
    for tab in [table, obj]:
        tab["arm"] = tab.name.str.replace(r"R\d+", "R", regex=True)
    ev["pair"] = (ev["first"] + "-" + ev["second"]).str.replace(r"R\d+", "R", regex=True)
    assert not table.isna().any().any() and not obj.isna().any().any()
    return table, ev, obj, pd.concat(records)


def summarize(panel):
    table, ev, obj, check = assess(panel)
    dest = RESULT / panel
    table.to_csv(dest / "scores.csv.gz", index=False)
    ev.to_csv(dest / "changes.csv.gz", index=False)
    obj.to_csv(dest / "objectives.csv", index=False)
    check.to_csv(dest / "moments.csv.gz", index=False)
    base = table.groupby(["arm", *INDEX])[METRICS + ["n"]].mean()
    assert base.groupby(level="arm").size().eq(len(SEEDS) * table.person.nunique()).all()
    base.groupby(level=["arm", "person"]).mean().to_csv(dest / "individual.csv")
    means = base.groupby("arm")[METRICS].mean().reset_index().assign(panel=panel)
    grouped = obj.groupby(["arm", "h", "seed"]).mean(numeric_only=True)
    grouped["response"] = grouped.B + grouped.W
    paired = grouped.loc["V"] - grouped.loc["R"]
    np.testing.assert_allclose(paired.response - paired.C, paired.gain, atol=1e-10, rtol=0)
    cols = ["B", "W", "response", "C", "gain", "target", "movement", "cosine", "unit_B"]
    response = paired[cols].reset_index().assign(panel=panel)
    grouped["net_flip"] = (grouped.gain > 0) & (grouped.no_B < 0)
    training = grouped.groupby("arm").mean().reset_index().assign(panel=panel)
    training["net_flips"] = grouped.groupby("arm").net_flip.sum().to_numpy()
    counts = ev.groupby(["pair", *INDEX])[["fixed", "harmed", "n"]].mean()
    events = counts.groupby(level="pair").sum().reset_index().assign(panel=panel)
    events["net"] = events.fixed - events.harmed
    diffs = []
    people = []
    for pair in PAIRS:
        a, b = pair.split("-")
        sub = base.loc[a] - base.loc[b]
        if a != "cpuU":
            block = counts.loc[pair]
            np.testing.assert_allclose(
                100 * (block.fixed - block.harmed) / block.n, sub.accuracy, atol=1e-9
            )
        people.append(sub.groupby("person").mean().reset_index().assign(pair=pair, panel=panel))
        for metric in METRICS:
            x = sub[metric]
            row = describe(x, panel=panel, pair=pair, metric=metric)
            u = x.groupby(level="person").mean()
            row["exclude_min"] = (u.sum() - u.min()) / (len(u) - 1)
            row["exclude_max"] = (u.sum() - u.max()) / (len(u) - 1)
            diffs.append(row)
    np.testing.assert_allclose(
        (base.loc["V"] - base.loc["G"]) - (base.loc["R"] - base.loc["G"]),
        base.loc["V"] - base.loc["R"],
        atol=1e-9,
        rtol=0,
    )
    df = pd.DataFrame(diffs)
    counts = table[table.arm == "R"].groupby(INDEX).size()
    assert counts.nunique() == 1
    detail = check[check.seed == SEEDS[0]]
    info = dict(
        panel=panel,
        people=table.person.nunique(),
        draws=counts.iloc[0],
        rms=np.sqrt(detail.retained.sum() / detail.energy.sum()),
        mean_err=check.mean_err.max(),
        gram_err=check.gram_err.max(),
        row_err=check.row_err.max(),
        direction=abs(check.mean_cos).max(),
        impossible_cols=(detail.energy > detail.bound).sum(),
        max_ratio=(detail.energy / detail.bound).max(),
    )
    per = detail.groupby("y")[["energy", "retained"]].sum()
    actions = per.assign(rms=np.sqrt(per.retained / per.energy), panel=panel).reset_index()
    pp = pd.concat(people)
    for name, frame in [
        ("levels", means),
        ("contrasts", df),
        ("changes", events),
        ("reward", training),
        ("response", response),
        ("people", pp),
        ("quality", pd.DataFrame([info])),
        ("actions", actions),
    ]:
        frame.to_csv(dest / (name + ".csv"), index=False)
    print(
        df[df.metric == "F1"][
            [
                "panel",
                "pair",
                "mean",
                "low",
                "high",
                "median",
                "up",
                "down",
                "same",
                "folds_down",
                "seeds_down",
            ]
        ]
        .round(3)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    for panel in sys.argv[1:] or PANELS:
        summarize(panel)
    if all((RESULT / k / "quality.csv").exists() for k in PANELS):
        for name in OUTPUTS:
            rows = [pd.read_csv(RESULT / k / (name + ".csv")) for k in PANELS]
            pd.concat(rows, ignore_index=True).to_csv(RESULT / (name + ".csv"), index=False)
