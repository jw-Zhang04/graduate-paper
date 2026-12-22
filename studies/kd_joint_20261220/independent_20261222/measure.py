"""One locked comparison, with paired new-user, action, training and teacher diagnostics."""
from run_heldout import (OUT, MODELS, FOLDS, SEEDS, ACT, N, K, ce, np, pd,
                         inputs, people, json)
from design import scores
import sys
from run_heldout import HERE
sys.path.insert(0, str(HERE.parent))
from reviewer_20261222.views.effects import endpoint
from score_assignment import INDEX, describe

ARMS = ("CE", "PG", "E")
PAIRS = ("E-PG", "E-CE", "PG-CE")
CORE = ["F1", "NLL", "accuracy", "stairs", "stairs_run"]
BY_CLASS = ["F1_" + a for a in ACT]


def check(d, test):
    records = []
    ledger = pd.read_csv(OUT / "teachers.csv")
    assert set(zip(ledger.h, ledger.v)) == {(h, v) for h in FOLDS for v in FOLDS if v != h}
    assert len(ledger) == 12
    for row in ledger.itertuples():
        fit = d[~d.fold.isin([row.h, row.v])]
        scored = d[d.fold == row.v]
        assert (row.n, row.n_score) == (len(fit), len(scored))
        for col, tab in [(row.train, fit), (row.score, scored), (row.outer, test[test.fold == row.h])]:
            assert list(map(int, col.split())) == people(tab)
    for h in FOLDS:
        t, valid = d[d.fold != h], test[test.fold == h]
        for s in SEEDS:
            path = MODELS / f"fold{h}_{s}"
            rec = json.loads(path.with_suffix(".json").read_text())
            assert path.with_suffix(".npz").is_file() and path.with_suffix(".pt").is_file()
            assert (rec["h"], rec["seed"], rec["step"]) == (h, s, N)
            assert rec["held"] == people(valid) and rec["train"] == people(t)
            assert (rec["n_test"], rec["n_fit"]) == (len(valid), len(t))
            if h == 0 and s == SEEDS[0]:
                assert rec["kd"]["matches_eager"] and rec["ce"]["matches_eager"]
            records.append({k:v for k,v in rec.items() if not isinstance(v, (dict, list))})
    return pd.DataFrame(records)


def performance(tab, z, **tag):
    y, persons = tab.y.to_numpy(), tab.person.to_numpy()
    assert z.shape == (len(tab), K) and np.isfinite(z).all()
    pred = z.argmax(1)
    for p, n, f1, nll, accuracy in scores(z, y, persons):
        take = persons == p
        cm = np.bincount(y[take] * K + pred[take], minlength=K*K).reshape(K, K)
        classes = 200 * cm.diagonal() / (cm.sum(0) + cm.sum(1))
        assert abs(classes.mean() - f1) < 1e-9
        stairs = cm[2:4]
        yield dict(**tag, person=p, n=n, F1=f1, NLL=nll, accuracy=accuracy,
                   stairs=100*stairs[:,2:4].sum()/stairs.sum(), stairs_run=100*stairs[:,1].sum()/stairs.sum(),
                   **dict(zip(BY_CLASS, classes)))


def collect(d, test):
    rows, response, flips, teachers = [], [], [], []
    with np.load(OUT / "teacher_outer.npz") as forests:
        for h in FOLDS:
            t = d[d.fold != h].reset_index(drop=True)
            held = test[test.fold == h]
            paired = held[held.paired]
            w = ce.weights(t.person.to_numpy(), t.y.to_numpy(), K)
            for v in FOLDS:
                if h == v:
                    continue
                p = forests[f"h{h}v{v}"]
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-10)
                # Only compare predictions, not a calibrated NLL for the tree.
                teachers.extend(performance(paired, np.log(p.clip(1e-15)), h=h, v=v))
            for s in SEEDS:
                with np.load(MODELS / f"fold{h}_{s}.npz") as f:
                    ids = f["ids"]
                    replay = ce.batches(len(t), np.random.default_rng([239, s, h]))
                    np.testing.assert_array_equal(ids, np.concatenate([next(replay) for _ in range(N)]))
                    count = np.bincount(ids, minlength=len(t))
                    assert count.min() > 0
                    weight = (w/count)[ids]
                    np.testing.assert_allclose(np.bincount(ids, weights=weight), w, atol=1e-12, rtol=0)
                    seen = t.iloc[ids].reset_index(drop=True)
                    q = {arm: f["q_" + arm] for arm in ("E", "PG")}
                    val = endpoint("", seen, weight, q, f)
                    val.pop("view")
                    response.append(dict(h=h, seed=s, **val))
                    pred = {}
                    for a in ARMS:
                        for step in (300, 600):
                            z = f[a if step == 600 else a + "_300"]
                            assert z.shape == (len(held) + len(t), K)
                            outer = z[:len(held)]
                            for pool, tab, part in (("test", held, outer), ("training", t, z[len(held):]),
                                                    ("matched", paired, outer[held.paired])):
                                rows.extend(performance(tab, part, h=h, seed=s, arm=a, step=step, pool=pool))
                        pred[a] = outer.argmax(1)
                    y = held.y.to_numpy()
                    for pair in PAIRS:
                        a, b = pair.split("-")
                        good, old = pred[a] == y, pred[b] == y
                        for person in people(held):
                            ix = held.person.to_numpy() == person
                            flips.append((h, person, s, pair, ix.sum(), (ix & good & ~old).sum(),
                                          (ix & ~good & old).sum(), (ix & ~good & ~old & (pred[a]!=pred[b])).sum()))
    score = pd.DataFrame(rows)
    assert not score.duplicated(["pool", "step", "arm", *INDEX]).any()
    assert len(score) == test.person.nunique() * len(SEEDS) * len(ARMS) * 2 * (len(FOLDS)+1)
    changes = pd.DataFrame(flips, columns="h person seed pair windows fixed harmed other_wrong".split())
    return score, pd.DataFrame(teachers).drop(columns="NLL"), pd.DataFrame(response), changes


def summarize():
    d, test, _, _ = inputs()
    audit = check(d, test)
    score, teachers, response, changes = collect(d, test)
    levels = score.groupby(["pool", "step", "arm"])[CORE + BY_CLASS].mean().reset_index()
    outer = score[score.pool == "test"].set_index(["step", "arm", *INDEX])[CORE+BY_CLASS].sort_index()
    people_rows, summary = [], []

    def compare(delta, pair, step, fields):
        for metric in fields:
            summary.append(describe(delta[metric], pair=pair, step=step, metric=metric))
        persons = delta.groupby(["h", "person"]).mean().reset_index()
        people_rows.append(persons.assign(pair=pair, step=step))
        np.testing.assert_allclose(persons.F1, persons[BY_CLASS].mean(1), atol=1e-9, rtol=0)

    for pair in PAIRS:
        a,b = pair.split("-")
        for step in (300, 600):
            delta = outer.loc[(step, a)] - outer.loc[(step, b)]
            compare(delta, pair, step, CORE + (BY_CLASS if step == 600 else []))
            if step == 600:
                events = changes[changes.pair == pair].set_index(INDEX)
                np.testing.assert_allclose(delta.accuracy, (100*(events.fixed-events.harmed)/events.windows).sort_index(),
                                           atol=1e-9, rtol=0)
    for arm in ARMS:
        later = outer.loc[(600, arm)] - outer.loc[(300, arm)]
        compare(later, arm, "600-300", CORE)
    contrast = pd.DataFrame(summary)
    ref = teachers.groupby(["h","person"])[["F1", "accuracy", "stairs"]].mean()
    quality = [ref.assign(arm="teacher")]
    matched = score[(score.pool=="matched") & (score.step==600)]
    for arm in ARMS:
        subset = matched[matched.arm==arm].groupby(["h","person"])[ref.columns].mean()
        quality.append(subset.assign(arm=arm))
    for name, table in (("scores", score), ("levels", levels), ("changes", changes), ("contrasts", contrast),
                        ("people", pd.concat(people_rows)), ("response", response), ("teachers_by_user", teachers),
                        ("matched", pd.concat(quality).reset_index()), ("checks", audit)):
        assert not table.isna().any().any()
        table.to_csv(OUT / (name + ".csv"), index=False)
    print(contrast[contrast.metric=="F1"][["pair","step","mean","low","high","median","up","down","same",
                                           "folds_down","seeds_down"]].round(4).to_string(index=False))
    print(levels[["pool","arm","step",*CORE]].round(4).to_string(index=False))
    print("response",response.mean().round(5).to_dict(),"flips", int(response.flip.sum()))
    print("changes",changes.groupby("pair")[["windows","fixed","harmed"]].sum())
    print("teacher",ref.mean().to_dict())


if __name__ == "__main__":
    summarize()
