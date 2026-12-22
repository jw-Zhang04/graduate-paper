"""Cross-person decodability. No tuning of readouts on the test people."""
from common import (
    RESULT,
    DS,
    SEEDS,
    FOLDS,
    np,
    pd,
    torch,
    classes,
    targets,
    reference,
    inputs,
    directory,
    ce,
)
from wisdm_reference import align, probabilities, teacher_features
from sklearn.ensemble import ExtraTreesClassifier
from train_width import load
from decisions import rank_probability, describe, INDEX, measures, EDGES

READ = RESULT / "readout"
TASKS = {"WS": (0, 2), "SR": (2, 1), "SW": (2, 0)}


def ridge(x, y, weight, test):
    # Fixed ridge on standardized predictors. Intercept is not penalized.
    x = x.astype(float)
    w = weight / weight.sum()
    avg = w @ x
    scale = np.sqrt(w @ np.square(x - avg))
    scale[scale < 1e-8] = 1
    a = (x - avg) / scale
    gram = (a.T * w) @ a
    mu = w @ y
    coef = np.linalg.solve(gram + 0.01 * np.eye(len(gram)), (a.T * w) @ (y - mu))
    return (test.astype(float) - avg) / scale @ coef + mu


@torch.inference_mode()
def hidden(ds, h, s, arm, tr, te, people):
    net, meta = load(directory(ds, h, s) / (arm + ".pt"))
    assert set(meta["people"]) == set(people)
    ht, hv, z = representation(net, tr, te)
    with np.load(directory(ds, h, s) / "scores.npz") as old:
        np.testing.assert_array_equal(z, old[arm])
    return ht, hv


@torch.inference_mode()
def representation(net, tr, te):
    features = []
    hook = net.head.register_forward_pre_hook(lambda mod, args: features.append(args[0]))
    for b in tr.split(512):
        net(b)
    z = torch.cat([net(b) for b in te.split(512)])
    hook.remove()
    H = torch.cat(features)
    assert H.shape == (len(tr) + len(te), 64)
    torch.testing.assert_close(net.head(H[len(tr) :]), z)
    return H[: len(tr)].numpy(), H[len(tr) :].numpy(), z.numpy()


def direct(q, table, mapping, name, ds, h, rows, corrections, full):
    # Keep the reference and its ablation on identical windows.
    pred = mapping[q.argmax(1)]
    pred6 = mapping[full.argmax(1)]
    for u, t in table.groupby("person"):
        i = t.index
        y = t.y.to_numpy()
        m = measures(y, q[i], mapping)
        rows.append(dict(ds=ds, h=h, person=u, seed=0, arm=name, **{k: m[k] for k in EDGES}))
        if name != "A":
            continue
        for a, act in enumerate(["walk", "run", "stairs", "stand", "sit"]):
            j = i[mapping[y] == a]
            correct = pred[j] == a
            correct6 = pred6[j] == a
            fixes = (~correct & correct6).sum()
            harms = (correct & ~correct6).sum()
            assert fixes - harms == correct6.sum() - correct.sum()
            corrections.append(
                dict(
                    ds=ds,
                    h=h,
                    person=u,
                    action=act,
                    n=len(j),
                    fix=fixes,
                    harm=harms,
                    change=100 * (fixes - harms) / len(j),
                )
            )


def shifts(frame, q, mapping, src, dst):
    # D=E-G on each window. Within each person/action, its mean also equals mean(E-PG).
    y = frame.y.to_numpy()
    residual = np.full(len(frame), np.nan)
    for (_, a), g in frame.groupby(["fold", "y"]):
        if mapping[a] != src:
            continue
        i = g.index
        w = 1 / g.groupby("person").person.transform("size").to_numpy()
        amount = q[i][:, mapping == dst].sum(1, dtype=float)
        rem = 1.0 - q[i, a].astype(float)
        share = (w @ amount) / (w @ rem)
        residual[i] = amount - rem * share
        assert abs(w @ residual[i]) < 1e-9
    return residual


def decode(x, xv, train, t, mapping, y, ty, shifts_by_task, tag, score_rows, mean_rows):
    who = t.person.to_numpy()
    for name, (src, dst) in TASKS.items():
        if name != "SW":
            i = (y == src) | (y == dst)
            w = ce.weights(train.person.to_numpy()[i], y[i], 5)
            z = ridge(x[i], np.where(y[i] == dst, 1.0, -1.0), w, xv)
            evaluate(z, ty, who, name, tag, score_rows)
        q, r = shifts_by_task[name]
        for a in np.flatnonzero(mapping == src):
            i = train.y.to_numpy() == a
            j = t.y.to_numpy() == a
            w = ce.weights(train.person.to_numpy()[i], y[i], 5)
            assert np.isfinite(q[i]).all() and np.isfinite(r[j]).all()
            guess = ridge(x[i], q[i], w, xv[j])
            for u in np.unique(who):
                v = who[j] == u
                mean_rows.append((*tag, u, name, a, v.sum(), r[j][v].mean(), guess[v].mean()))


def evaluate(z, ty, who, name, tag, rows):
    src, dst = TASKS[name]
    for u in np.unique(who):
        pos = (ty == dst) & (who == u)
        neg = (ty == src) & (who == u)
        auc = rank_probability(z, pos, neg)
        e1 = 100 * ((z[neg] > 0) + 0.5 * (z[neg] == 0)).mean()
        e2 = 100 * ((z[pos] < 0) + 0.5 * (z[pos] == 0)).mean()
        rows.append((*tag, u, name, auc, (e1 + e2) / 2, e1, e2))


def classifier(xx, y, xv, q):
    result = {}
    for f, name in [(64, "X"), (32, "A")]:
        clf = ExtraTreesClassifier(
            n_estimators=128,
            min_samples_leaf=5,
            criterion="entropy",
            max_features=8,
            class_weight="balanced",
            random_state=7201,
            n_jobs=1,
        )
        clf.fit(xx[:, :f], y)
        result[name] = probabilities(clf, xv[:, :f])
    np.testing.assert_array_equal(result["X"], q)
    return result


def run(ds):
    torch.set_num_threads(1)
    d, x, raw, test, acc, ref_index = inputs(ds)
    mapping = classes(ds)
    if ds == "WISDM":
        six, valid, _ = align(test, acc)
    else:
        six, valid = raw[ref_index], ref_index >= 0
    ref = reference(ds, test.assign(paired_row=ref_index))
    np.testing.assert_array_equal(np.isfinite(ref).all(1), valid)
    np.testing.assert_array_equal(six[valid, :, :3], acc[valid])
    features = teacher_features(raw)
    val = teacher_features(six[valid]) if ds == "WISDM" else features[ref_index[valid]]
    tr = ce.worker_args(d.assign(**{"eval": False}), x, {})[0]
    te = ce.worker_args(test.assign(**{"eval": False}), acc, {})[0]
    # Different array strides can change float32 summation order in RMS.
    a = raw[:, :, :3]
    np.testing.assert_array_equal(a, x[:, :, :3])
    norm = a / np.sqrt((a * a).mean((1, 2), keepdims=True))
    np.testing.assert_allclose(tr.transpose(0, 2, 1), norm, rtol=5e-7, atol=0)
    print(ds, "max RMS-normalized difference", abs(tr.transpose(0, 2, 1) - norm).max(), flush=True)
    direct_rows, fixes, scores, means = [], [], [], []
    for h in FOLDS:
        i = d.fold.to_numpy() != h
        j = test.fold.to_numpy() == h
        tx = torch.from_numpy(tr[i])
        vx = torch.from_numpy(te[j])
        train = d[i].reset_index(drop=True)
        t = test[j & valid].reset_index(drop=True)
        assert set(train.person).isdisjoint(t.person)
        xx, xv = features[i], val[j[valid]]
        y, ty = mapping[train.y], mapping[t.y]
        q = ref[j & valid]
        directq = classifier(xx, train.y.to_numpy(), xv, q)
        if ds == "WISDM":
            directq["deep"] = reference(ds, test, "deep")[j & valid]
        for name, vals in directq.items():
            direct(vals, t, mapping, name, ds, h, direct_rows, fixes, q)
            for task in ("WS", "SR"):
                a, b = TASKS[task]
                margin = vals[:, mapping == b].max(1) - vals[:, mapping == a].max(1)
                evaluate(margin, ty, t.person.to_numpy(), task, (ds, h, 0, "native_" + name), scores)
        pg, e = targets(ds, d, h)["tree"]
        deltas = {}
        for k, (a, b) in TASKS.items():
            delta = shifts(train, e, mapping, a, b)
            truth = shifts(t, q, mapping, a, b)
            eq = delta - (e - pg)[:, mapping == b].sum(1)
            grouped = train.assign(err=eq).groupby(["person", "y"]).err.mean()
            assert grouped.abs().max() < 1e-7
            deltas[k] = (delta, truth)

        def read(a, b, s, arm):
            decode(a, b, train, t, mapping, y, ty, deltas, (ds, h, s, arm), scores, means)

        read(xx[:, :32], xv[:, :32], 0, "A")
        read(xx, xv, 0, "X")
        for s in SEEDS:
            for arm, label in [("CE", "H"), ("PG2", "PG"), ("E2", "E")]:
                ht, hv = hidden(ds, h, s, arm, tx, vx, train.person)
                hv = hv[valid[j]]
                read(ht, hv, s, label)
                if label == "H":
                    read(np.c_[ht, xx[:, 32:]], np.c_[hv, xv[:, 32:]], s, "Hplus")
        print(ds, h, "exact teacher and feature replays", len(t), flush=True)
    columns = ["ds", "h", "seed", "arm", "person", "task"]
    pd.DataFrame(direct_rows).to_csv(READ / f"{ds}_direct.csv", index=False)
    pd.DataFrame(fixes).to_csv(READ / f"{ds}_corrections.csv", index=False)
    pd.DataFrame(scores, columns=columns + ["AUC", "BER", "forward", "reverse"]).to_csv(
        READ / f"{ds}_pairs.csv.gz", index=False
    )
    pd.DataFrame(means, columns=columns + ["original_label", "n", "truth", "pred"]).to_csv(
        READ / f"{ds}_mean.csv.gz", index=False
    )


def report():
    get = lambda name: pd.concat([pd.read_csv(READ / f"{ds}_{name}") for ds in DS], ignore_index=True)
    d = get("direct.csv")
    t = get("pairs.csv.gz")
    means = get("mean.csv.gz")
    assert not means.duplicated(["ds", "h", "seed", "arm", "person", "task", "original_label"]).any()
    parity = []
    for (ds, task), g in t.groupby(["ds", "task"]):
        tables = {key: part.set_index(INDEX).sort_index()[["AUC", "BER"]] for key, part in g.groupby("arm")}
        for x, y in (("native_X", "native_A"), ("X", "A"), ("Hplus", "H"), ("E", "PG"), ("H", "A")):
            a, b = tables[x], tables[y]
            if len(b) != len(a):
                b = b.droplevel("seed").reindex(a.index.droplevel("seed"))
                b.index = a.index
            for metric in a:
                parity.append(
                    describe(a[metric] - b[metric], ds=ds, task=task, pair=x + "-" + y, metric=metric)
                )
    pd.DataFrame(parity).to_csv(READ / "differences.csv", index=False)
    raw = get("corrections.csv")
    correction = raw.groupby(["ds", "action"]).agg(
        fix=("fix", "sum"), harm=("harm", "sum"), net=("change", "mean")
    )
    correction.to_csv(READ / "sensor_correction.csv")
    direct = d.groupby(["ds", "arm"])[list(EDGES)].mean()
    direct.to_csv(READ / "sensor.csv")
    print(direct.round(2).to_string())
    rates = t.groupby(["ds", "arm", "task"])[["AUC", "BER", "forward", "reverse"]].mean()
    rates.to_csv(READ / "separation.csv")
    print(rates[["BER", "AUC"]].unstack("task").round(2).to_string())
    stats = []
    for ix, g in means.groupby(["ds", "task", "arm", "seed"]):
        # Each participant receives equal weight. In split stair tasks both labels are always present.
        assert g.groupby("person").size().nunique() == 1
        v, p = g.truth.to_numpy(), g.pred.to_numpy()
        assert abs(v.mean()) < 1e-10
        stats.append(
            (
                *ix,
                g.person.nunique(),
                np.sqrt(np.mean(v**2)),
                np.corrcoef(v, p)[0, 1],
                1 - np.sum((v - p) ** 2) / np.sum(v**2),
                np.mean(np.sign(v) == np.sign(p)),
            )
        )
    cols = ["ds", "task", "arm", "seed", "people", "truth_rms", "corr", "skill", "direction"]
    table = pd.DataFrame(stats, columns=cols)
    table.to_csv(READ / "mean_per_seed.csv", index=False)
    detail = table.groupby(["ds", "task", "arm"])[cols[4:]].mean()
    detail.to_csv(READ / "mean.csv")
    print(detail[["corr", "skill"]].unstack("arm").round(2).to_string())


if __name__ == "__main__":
    import sys

    READ.mkdir(exist_ok=True)
    for ds in sys.argv[1:] or DS:
        if ds != "report":
            run(ds)
    if all((READ / f"{ds}_mean.csv.gz").exists() for ds in DS):
        report()
