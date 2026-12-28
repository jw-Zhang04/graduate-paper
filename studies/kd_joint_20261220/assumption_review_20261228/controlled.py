"""Rebuild the original streams and compare two teacher inputs under two fixed rules."""
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
C = HERE.parent / "review_20261227/comparison"
OUT = HERE / "controlled"
sys.path.insert(0, str(C))
from reference import FAIR, base, torch, DS, FOLDS
from common import tc, ce, rows, forest, load, order, controls, SEEDS, M
from inner_fit import transformed
from methods import structured
from partitions import purity


def features_for(ds, d, raw):
    x = ce.train.teacher_features(raw)
    models = {}
    for a, b in combinations(FOLDS, 2):
        use = ~d.fold.isin([a, b])
        assert set(d.person[use]).isdisjoint(d.person[~use])
        for axes, width in [(3, 32), (6, 64)]:
            clf = forest(d[use], x[use, :width])
            models[a, b, axes] = models[b, a, axes] = clf
    return x[:, :32], models


def score_teacher(t, raw, models, h, s, sched):
    ids, six, _ = transformed(raw, h, s, sched)
    x = ce.train.teacher_features(six)
    result = {}
    for axes, width in [(3, 32), (6, 64)]:
        q = np.full((len(x), t.y.nunique()), np.nan, dtype="float32")
        for v in t.fold.unique():
            take = t.fold.values[ids] == v
            clf = models[h, v, axes]
            q[take] = ce.train.soften(clf.predict_proba(x[take, :width]).astype("float32"))
        assert np.isfinite(q).all() and q.min() > 0
        result[axes] = q
    return result


def moment(t, one, w):
    k = t.shape[1]
    m = (t * (1 - one)).sum(1)
    b = np.average(m, weights=w)
    u = (1 - one) / (k - 1)
    avg = lambda x: np.average(x, weights=w)
    smooth = k / (k - 1) * b * b
    variation = k / (k - 1) * avg((m - b) ** 2)
    skew = avg(((t * (1 - one) - m[:, None] * u) ** 2).sum(1))
    total = avg(((t - one) ** 2).sum(1))
    assert abs(total - smooth - variation - skew) < 1e-8
    return dict(
        b=b,
        uniform=smooth,
        variation=variation,
        rival=skew,
        total=total,
        nonuniform_pct=100 * (variation + skew) / total,
        rival_pct=100 * skew / (variation + skew),
    )


def group_stats(ds, t, owners, ids, w):
    # Collapse augmentations onto original window IDs before measuring concentration.
    exposure = np.bincount(ids.ravel(), w, minlength=len(t))
    keep = exposure > 0
    sub = t[keep].reset_index(drop=True)
    w0 = exposure[keep]
    rec = {"KU": "file", "MOT": "trial", "AICOS": "name"}.get(ds)
    data = {}
    for name in ["Signal", "R1", "R2"]:
        owner = owners[name][keep]
        who = purity(sub, w0, owner)
        record, within = np.nan, np.nan
        if rec:
            code = sub.groupby(["person", rec]).ngroup()

            # Same normalized association at record level and conditional on person.
            def association(cols):
                block = sub.groupby(cols).ngroup()
                x = pd.DataFrame(dict(block=block, owner=owner, rec=code, w=w0))

                def sim(keys):
                    v = x.groupby(keys + ["rec"]).w.sum()
                    return (v**2 / v.groupby(level=list(range(len(keys)))).transform("sum")).sum()

                b = sim(["block"])
                return (sim(["block", "owner"]) - b) / (w0.sum() - b)

            record = association(["fold", "y"])
            within = association(["person", "y"])
        n = sub.assign(g=owner).groupby(["fold", "y", "g"]).size()
        data[name] = np.array([who, record, within, len(sub), n.mean(), n.min()])
    values = {}
    for name, v in [("signal", data["Signal"]), ("random", (data["R1"] + data["R2"]) / 2)]:
        values.update(
            {
                name + "_" + k: x
                for k, x in zip(
                    ["person", "record", "record_within_person", "unique", "per_group", "smallest"], v
                )
            }
        )
    return values


def run(ds):
    plan = pd.read_csv(C / "locks" / f"{ds}_locked.csv").query("mode=='tuned'").set_index(["h", "arm"])
    common = pd.read_csv(M / "steps.csv").query("ds==@ds").set_index("h")
    d, raw, x, ev, test = load(ds)
    features, models = features_for(ds, d, raw)
    for h in FOLDS:
        dest = OUT / f"{ds}_{h}.npz"
        log = OUT / f"{ds}_{h}.csv"
        if dest.exists() and log.exists():
            continue
        keep = (d.fold != h).to_numpy()
        held = (ev.fold == h).to_numpy()
        t = d[keep].reset_index(drop=True)
        assert set(t.person).isdisjoint(ev.person[held])
        owners = tc.groups(t, features[keep], DS.index(ds))
        train, query = x[keep], test[held].cuda()
        n = int(common.loc[h, "steps"])
        sig = plan.loc[h, "Signal"]
        nm = int(plan.loc[(h, "Mass"), "steps"])
        audit = pd.read_csv(C / "outer" / f"{ds}_{h}.csv")
        scores, stats = {}, []
        with np.load(FAIR / "common" / f"{ds}.npz", allow_pickle=False) as old:
            for seed in SEEDS:
                sched = tc.streams(train, h, seed, 600, t.y.nunique())
                qs = score_teacher(t, raw[keep], models, h, seed, sched)
                batches = sched[1][0].cpu().numpy()
                row = dict(ds=ds, h=h, seed=seed, n=n, mass_steps=nm, signal_steps=sig.steps)

                def save(name, vals):
                    row.update({name + "_" + k: v for k, v in vals.items()})

                def prep(length, axes):
                    ids = batches[: min(600, int(length))]
                    e = qs[axes][: ids.size]
                    fr, w, one, beta = rows(t, ids, e)
                    targets, lam, _ = controls(e, one, w, beta)
                    return ids, e, fr, w, one, targets["Mass"], lam

                ids, e, fr, w, one, target, lam = prep(nm, 6)
                aa = audit[(audit.seed == seed) & audit.configs.str.split().map(lambda x: "Mass_0" in x)]
                assert len(aa) == 1 and abs(lam - aa.mass_lam.iloc[0]) < 1e-10
                save("tuned_mass", dict(lam=lam, **moment(target, one, w)))
                ids, e, fr, w, one, _, _ = prep(sig.steps, 6)
                row.update(group_stats(ds, t, owners, ids, w))
                bank, _ = structured(e, fr, w, owners["Signal"][ids.ravel()], float(sig.value))
                save("tuned_signal", moment(bank["Signal"], one, w))
                targets = {}
                for axes in [3, 6]:
                    ids, e, fr, w, one, target, lam = prep(n, axes)
                    targets[f"Mass{axes}"] = target
                    targets[f"Fixed{axes}"] = (0.8 * one + 0.2 * e.astype(float)).astype("float32")
                    wrong = e.argmax(1) != fr.y.values
                    mat = one.T @ (np.eye(e.shape[1])[e.argmax(1)] * w[:, None])
                    teacher_f1 = (200 * mat.diagonal() / (mat.sum(1) + mat.sum(0))).mean()
                    save(
                        f"t{axes}",
                        dict(
                            lam=lam,
                            teacher_f1=teacher_f1,
                            teacher_nll=np.average(-np.log(e[one == 1]), weights=w),
                            error=100 * np.average(wrong, weights=w),
                            error_conf=np.average(e.max(1)[wrong], weights=w[wrong]),
                            **moment(target, one, w),
                        ),
                    )
                m = min(n, 600)
                prefix = (sched[0], [v[:m] for v in sched[1]], sched[2])
                prefix, ix = tc.extend(prefix, n, h, seed)
                q = {k: order(v, ix, m) for k, v in targets.items()}
                _, z, _, _ = tc.solve(
                    train, t, query, h, seed, n, q, presentations=prefix, criterion=base.soft_ce
                )
                np.testing.assert_array_equal(z["Mass6"], old[f"fold{h}_{seed}_Mass"])
                scores.update({f"{seed}_{arm}": v for arm, v in z.items()})
                stats.append(row)
                print(ds, h, seed, "exact replay", flush=True)
        np.savez_compressed(dest, **scores)
        pd.DataFrame(stats).to_csv(log, index=False)


if __name__ == "__main__":
    base.setup()
    OUT.mkdir(exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in DS:
            run(ds)
    torch.cuda.synchronize()
