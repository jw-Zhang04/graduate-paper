"""Paired, person-weighted E-PG contrasts. One score per original window in the endpoint audit."""
from train_pairs import OUT, FOLDS, PANELS, SEEDS, ce, np, pd, sys, json, steps
from design import ROOT, source, scores
from score_assignment import account, describe, INDEX
from replay import project

ARMS = ["CE", "rawPG", "rawE", "syncPG", "syncE"]
METRICS = ["F1", "NLL", "accuracy", "stairs", "stairs_run"]
PAIRS = ("rawE-rawPG", "syncE-syncPG", "syncE-rawE", "syncPG-rawPG",
         "rawE-CE", "rawPG-CE", "syncE-CE", "syncPG-CE")


def endpoint(view, t, w, q, f):
    base, full = view + "PG", view + "E"
    target = {"G": q[base], "E": q[full]}
    z = {"G_train": f["train_" + base], "E_train": f["train_" + full]}
    _, b, within, cost, gain, no_b, flip, *_ = next(account(t, target, z, w))
    ix = np.arange(len(t)), t.y.to_numpy()
    np.testing.assert_array_equal(q[full][ix], q[base][ix])
    delta = q[full].astype(float) - q[base]
    return dict(view=view, B=b, W=within, C=cost, gain=gain, no_B=no_b, flip=flip,
                rms=np.sqrt(np.average((delta**2).sum(1), weights=w)))


def collect(panel):
    ds = PANELS[panel]
    origin, dest = ROOT / "selection/results" / ds, OUT / panel
    d, test = [pd.read_csv(origin / f"{key}.csv.gz") for key in ("train", "evaluation")]
    group = np.arange(5) if ds == "WISDM" else np.array([2, 2, 0, 1, 4, 3])
    rows, log, checks, counts = [], [], [], []
    for h in FOLDS:
        train = d[d.fold != h].reset_index(drop=True)
        valid = test[test.fold == h]
        assert set(train.person).isdisjoint(valid.person)
        old = source(panel, train, h)
        pg = project(old["E"].astype(float), old["G"].astype(float), train).astype("float32")
        y = valid.y.to_numpy()
        who = valid.person.to_numpy()
        weights = ce.weights(train.person.to_numpy(), train.y.to_numpy(), len(group))
        for seed in SEEDS:
            key = dest / f"fold{h}_{seed}"
            meta = json.loads(key.with_suffix(".json").read_text())
            assert key.with_suffix(".pt").is_file()
            assert (meta["panel"], meta["h"], meta["seed"], meta["step"]) == (panel, h, seed, steps(ds,h))
            assert set(meta["train_people"]) == set(train.person) and set(meta["test_people"]) == set(who)
            if h == 0 and seed == SEEDS[0]:
                assert meta["kd"]["matches_eager"] and (panel == "deep" or meta["ce"]["matches_eager"])
            checks.append({k: v for k,v in meta.items() if not isinstance(v, (dict, list))})
            with np.load(key.with_suffix(".npz")) as f:
                ids = f["ids"]
                assert ids.shape == (meta["step"]*96,)
                order = ce.batches(len(train), np.random.default_rng([239,seed,h]))
                np.testing.assert_array_equal(ids, np.concatenate([next(order) for _ in range(meta["step"])]))
                w = (weights / np.bincount(ids, minlength=len(train)))[ids]
                np.testing.assert_allclose(np.bincount(ids, weights=w), weights, atol=1e-12)
                t = train.iloc[ids].reset_index(drop=True)
                q = {a: f["q_"+a] for a in ARMS[1:]}
                np.testing.assert_array_equal(q["rawE"], old["E"][ids])
                np.testing.assert_array_equal(q["rawPG"], pg[ids])
                for view in ("raw", "sync"):
                    log.append(dict(panel=panel, h=h, seed=seed, **endpoint(view, t, w, q, f)))
                correct = {}
                for a in ARMS:
                    z = f[a]
                    assert np.isfinite(z).all() and z.shape == (len(y),len(group))
                    pred = z.argmax(1)
                    correct[a] = pred == y
                    for p,n,score,nll,acc in scores(z,y,who):
                        stairs = group[pred[(who == p) & (group[y] == 2)]]
                        rows.append((panel,h,p,seed,a,n,score,nll,acc,
                                     100*(stairs==2).mean(),100*(stairs==1).mean()))
                for pair in PAIRS[:2]:
                    a,b = pair.split("-")
                    counts.append((panel,h,seed,pair,len(y),(correct[a]&~correct[b]).sum(),
                                   (correct[b]&~correct[a]).sum()))
    scores_by = pd.DataFrame(rows, columns=["panel",*INDEX,"arm","n",*METRICS])
    assert not scores_by.duplicated([*INDEX,"arm"]).any() and not scores_by.isna().any().any()
    assert len(scores_by) == test.person.nunique() * len(SEEDS) * len(ARMS)
    events = pd.DataFrame(counts,columns="panel h seed pair n fixed harmed".split())
    return scores_by, pd.DataFrame(log), pd.DataFrame(checks), events

def summarize(panel):
    lev, log, audit, flips = collect(panel)
    dest = OUT / panel
    base = lev.set_index(["arm",*INDEX])[METRICS].sort_index()
    delta = {}
    people, summary = [], []
    for pair in PAIRS:
        a,b = pair.split("-")
        delta[pair] = base.loc[a]-base.loc[b]
    delta["interaction"] = delta[PAIRS[1]] - delta[PAIRS[0]]
    np.testing.assert_allclose(delta["interaction"],delta[PAIRS[2]]-delta[PAIRS[3]],atol=1e-10)
    for pair, df in delta.items():
        for metric in METRICS:
            summary.append(describe(df[metric], panel=panel, pair=pair, metric=metric))
        people.append(df.groupby("person").mean().reset_index().assign(pair=pair,panel=panel))
    norm = lev.groupby(["panel","arm"])[METRICS].mean().reset_index()
    loss = log.groupby(["panel","view"]).mean(numeric_only=True).drop(columns=["h","seed","flip"])
    loss["flips"] = log.groupby(["panel","view"]).flip.sum()
    df = pd.DataFrame(summary)
    assert np.isfinite(log.select_dtypes("number").to_numpy()).all()
    lev.to_csv(dest / "scores.csv.gz",index=False)
    for file,values in (("levels",norm),("contrasts",df),("people",pd.concat(people)),("objectives",log),
                        ("reward",loss.reset_index()),("changes",flips),("checks",audit)):
        values.to_csv(dest / (file+".csv"),index=False)
    print(df[(df.metric == "F1") & (df.pair.isin([*PAIRS[:4],"interaction","syncPG-CE"]))]
          [["panel","pair","mean","low","high","median","up","down","folds_down","seeds_down"]]
          .round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    for panel in sys.argv[1:] or PANELS:
        summarize(panel)
    if all((OUT / p / "checks.csv").exists() for p in PANELS):
        for key in ("levels","contrasts","people","objectives","reward","changes","checks"):
            pd.concat([pd.read_csv(OUT / p / (key+".csv")) for p in PANELS]).to_csv(OUT/(key+".csv"),index=False)
