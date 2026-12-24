"""Post-hoc diagnostics. No student fitting, checkpoint selection or external code."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
P = HERE.parent / "mechanism_20261222/projection"
sys.path[:0] = [str(P / "pairing/sensors"), str(P), str(P.parent)]
from fit_acc import teachers, inputs, ce
from targets import projected, teacher_parts
from projection.analyze import read_logits, SEEDS, weight_draw
from wisdm_reference import align
from projection.relations.paths.analyze_paths import LABELS


def recoverability(d, six):
    # Only the normalized acceleration features are available from the student's input.
    features = ce.train.teacher_features(six)[:, :32].astype(float)

    def log_rms(a):
        return 0.5 * np.log(np.mean(a.astype(float) ** 2, axis=(1, 2)))

    table = pd.DataFrame(np.c_[log_rms(six[:, :, 3:]), log_rms(six[:, :, :3]), features])
    assert np.isfinite(table).all().all() and len(d) == 3684 and d.person.nunique() == 18
    within = table - table.groupby([d.person, d.file]).transform("mean")
    out = []
    for mode, data in [("action", table), ("record", within)]:
        for act, ix in d.groupby("y").indices.items():
            t = d.iloc[ix]
            w = 1 / t.groupby("person").y.transform("size").to_numpy()
            target = data.iloc[ix, 0].to_numpy()
            base = np.zeros_like(target)
            for name, cols in [("amplitude", [1]), ("normalized", range(2, 34)), ("both", range(1, 34))]:
                x = data.iloc[ix, cols].to_numpy()
                pred = np.empty_like(target)
                for h, hold in t.groupby("fold").indices.items():
                    fit = (t.fold != h).to_numpy()
                    mu = np.average(x[fit], axis=0, weights=w[fit])
                    sd = np.sqrt(np.average((x[fit] - mu) ** 2, axis=0, weights=w[fit]))
                    z = (x - mu) / np.where(sd == 0, 1, sd)
                    model = Ridge(alpha=1.0).fit(z[fit], target[fit], sample_weight=w[fit])
                    pred[hold] = model.predict(z[hold])
                    if mode == "action":
                        base[hold] = np.average(target[fit], weights=w[fit])
                a, b = (target - pred) ** 2, (target - base) ** 2
                gain = 100 * (1 - (w @ a) / (w @ b))
                wins = sum(a[j].mean() < b[j].mean() for j in t.groupby("person").indices.values())
                out.append([mode, LABELS["KU"].split()[act], name, len(t), t.file.nunique(), gain, wins])
    return pd.DataFrame(out, columns="mode activity input windows records gain_pct positive_people".split())


def references(ds, d, raw, test, ev, ref, archive):
    ok = archive["valid"]
    if ds == "WISDM":
        six, valid, _ = align(test, ev)
        np.testing.assert_array_equal(ok, valid)
    else:
        assert (ref >= 0).all() and ok.all()
        six = raw[ref]
        np.testing.assert_array_equal(six[:, :, :3], ev)
    t = test[ok].reset_index(drop=True)
    x = ce.train.teacher_features(six[ok])
    r = np.zeros((2, len(t), t.y.nunique()))
    for h, ix in t.groupby("fold").indices.items():
        train = d[d.fold != h].reset_index(drop=True)
        rows = t.iloc[ix].reset_index(drop=True)
        assert set(train.person).isdisjoint(rows.person)
        models = teachers(train, raw[d.fold != h], h)
        for (v, dim), model in models.items():
            prob = model.predict_proba(x[ix, :dim])
            pred = ce.train.soften(prob.astype("float32")).astype("float32")
            if dim == 64:
                np.testing.assert_allclose(pred, archive[f"original_{h}_{v}"], atol=1e-7, rtol=0)
            q, c, _, _ = projected(teacher_parts(pred.astype(float), rows), rows, np.ones(len(ix)))
            r[dim // 32 - 1, ix] += (q - c) / 3
        print(ds, h, "paired teacher references checked", flush=True)
    assert abs(r.sum(-1)).max() < 1e-10 and abs(r[:, np.arange(len(t)), t.y]).max() < 1e-12
    return t, r


def unit(a):
    return a / np.linalg.norm(a, axis=(-2, -1), keepdims=True)


def compare(ds):
    d, _, raw, test, ev, ref = inputs(ds)
    if ds == "KU":
        recoverability(d, raw).to_csv(HERE / "recoverability.csv", index=False, float_format="%.8f")
    with np.load(P.parent / "transfer" / f"{ds}.npz") as archive:
        ok = archive["valid"]
        t, r = references(ds, d, raw, test, ev, ref, archive)

    def logits(folder, names):
        z = read_logits(P / folder / f"{ds}.npz", names, test)
        return {key: value[:, ok] for key, value in z.items()}

    swaps = ["swap1", "swap2", "swap3"]
    z3 = logits("pairing/sensors", ["orig"] + swaps)
    z6 = logits("pairing", swaps)
    z = logits("", ["P2", "C"])
    z.update(logits("joint/use", ["RotP"]))
    z.update({"acc": z3.pop("orig")})
    for i, key in enumerate(swaps):
        z[f"a{i}"] = z3[key]
        z[f"g{i}"] = z6[key]

    y = t.y.to_numpy()
    truth = np.eye(t.y.nunique())[y]
    # Within each window, drop the true class and center the remaining scores.
    delta = np.stack([z["acc"] - np.mean(list(z3.values()), axis=0),
                      z["P2"] - np.mean(list(z6.values()), axis=0)]) * (1 - truth)
    delta = (delta - delta.sum(-1, keepdims=True) / (truth.shape[1] - 1)) * (1 - truth)
    labels = {k: v.argmax(-1) for k, v in z.items()}
    results = []
    for person, ix in t.groupby("person").indices.items():
        def f1(pred):
            observed = truth[ix]
            guess = np.eye(truth.shape[1])[pred[:, ix]]
            return 200 * ((guess * observed).sum(1) / (guess.sum(1) + observed.sum(0))).mean(1)

        scores = {k: f1(v) for k, v in labels.items()}
        g = pd.DataFrame({"seed": SEEDS, "ds": ds, "person": person, "fold": t.fold.iloc[ix[0]], "n": len(ix)})
        for arm in ("C", "RotP"):
            change = z["P2"][:, ix] - z[arm][:, ix]
            dots = (r[1, ix] * change).sum(-1)
            g["M_" + arm] = dots.mean(1)
            g["F1_" + arm] = scores["P2"] - scores[arm]
            if arm == "RotP":
                g["M_equal_actions"] = np.mean([dots[:, y[ix] == j].mean(1) for j in np.unique(y)], axis=0)
                same = labels["P2"][:, ix] == labels[arm][:, ix]
                g["M_unchanged"] = (dots * same).mean(1)
                g["same_pct"] = same.mean(1) * 100
        rr, dz = r[:, ix], delta[:, :, ix]
        diff = unit(rr)[1] - unit(rr)[0]
        g["match6"] = (diff * unit(dz[1])).sum((1, 2))
        g["match3"] = (-diff * unit(dz[0])).sum((1, 2))
        g["match"] = g.match6 + g.match3
        g["raw"] = ((rr[1] - rr[0]) * (dz[1] - dz[0])).sum(-1).mean(1)
        g["F1_orig"] = scores["P2"] - scores["acc"]
        g["F1_interaction"] = g.F1_orig - np.mean([scores[f"g{i}"] - scores[f"a{i}"] for i in range(3)], axis=0)
        results.append(g)
    return pd.concat(results, ignore_index=True)


def intervals(results):
    """Resample paired seeds and people, retaining each library's original folds."""
    rng = np.random.default_rng(20261223)
    keys = ["M_RotP", "F1_RotP", "match", "match6", "match3", "F1_interaction"]
    all_draws = []
    for ds, table in results.groupby("ds"):
        people = weight_draw(rng, table.person.nunique())
        seeds = weight_draw(rng, table.seed.nunique())
        samples = []
        for key in keys:
            values = table.pivot(index="person", columns="seed", values=key).to_numpy()
            samples.append(((people @ values) * seeds).sum(axis=1))
        all_draws.append(np.stack(samples))
        print(ds, keys, np.quantile(samples, [0.025, 0.975], axis=1).T.round(7))
    print("equal datasets", keys, np.quantile(np.mean(all_draws, axis=0), [0.025, 0.975], axis=1).T.round(7))


if __name__ == "__main__":
    results = pd.concat([compare(ds) for ds in ("KU", "MOT", "WISDM")], ignore_index=True)
    assert len(results) == 90 * 6 and results.n.sum() == 35661 * 6 and not results.isna().any().any()
    results.to_csv(HERE / "responses.csv.gz", index=False, float_format="%.12g",
                   compression={"method": "gzip", "mtime": 0})
    intervals(results)
