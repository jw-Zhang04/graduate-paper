"""Paired accounting from the saved logits. No model fitting or selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[3] / "archives/HAR_20261226/matched_cnn"
OUT = HERE / "results"
DATA = {"MOT": (24, 10709, "down up walk run stand sit"),
        "UCI": (17, 5902, "walk up down sit stand lie")}
SEEDS = (9101, 9102, 9103, 9201, 9202, 9203)
ARMS = "ls direct tree3 tree6 cnn3 cnn6 global3 global6".split()
TEACHERS = ["Ttree3", "Ttree6", "Tcnn3", "Tcnn6"]
KEY = ["dataset", "view", "person", "fold", "seed"]
PANEL = KEY[:2]


def f1(y, pred):
    m = np.bincount(6*y + pred, minlength=36).reshape(6, 6)
    assert (m.sum(1) > 0).all()
    return 200*m.diagonal() / (m.sum(0)+m.sum(1))


def credit(y, new, old):
    # Exact per-window attribution as in review_7d3a564/audit_mechanism.py.
    def counts(p):
        return np.bincount(p, minlength=6)
    tn, to = counts(y[new == y]), counts(y[old == y])
    dn, do = counts(y)+counts(new), counts(y)+counts(old)
    hit = (1/dn + 1/do)[y] * ((new == y).astype(int) - (old == y))
    cost = (tn + to)/(dn*do)
    c = (hit + cost[old] - cost[new])*100/6
    assert abs(c.sum() - (f1(y, new)-f1(y, old)).mean()) < 1e-9
    return c


def subjects(dataset, view, h, seed, file):
    with np.load(file, allow_pickle=False) as data:
        ids = data["person"]
        assert all(data[m].shape == (len(ids), 6) for m in ARMS+TEACHERS)
        p = {m: softmax(data[m].astype(float), 1) for m in ARMS}
        p.update({m: data[m].astype(float) for m in TEACHERS})
        assert all(np.max(abs(t.sum(1)-1)) < 1e-6 for t in p.values())
        for person in np.unique(ids):
            take = ids == person
            meta = dict(dataset=dataset, view=view, seed=seed, fold=h, person=person)
            yield meta, data["y"][take], data["row"][take], {m: q[take] for m, q in p.items()}


def account(meta, y, prob, scores, changes, groups):
    names = DATA[meta["dataset"]][2].split()
    pred = {m: p.argmax(1) for m, p in prob.items()}
    ok = {m: p == y for m, p in pred.items()}
    i = np.arange(len(y))
    for m in prob:
        f = f1(y, pred[m])
        scores.append(dict(**meta, arm=m, n=len(y), f1=f.mean(), acc=100*ok[m].mean(),
                           nll=-np.log(prob[m][i, y]).mean(), **dict(zip(names, f))))
    for new, old in [("direct", "ls"), ("tree6", "tree3"), ("cnn6", "cnn3"), ("global6", "global3"),
                     ("cnn6", "ls"), ("tree6", "ls"), ("global6", "ls"), ("cnn6", "tree6")]:
        c = credit(y, pred[new], pred[old])
        fix = ok[new] & ~ok[old]
        harm = ok[old] & ~ok[new]
        value = dict(fix=100*fix.mean(), harm=100*harm.mean(), net_acc=100*(fix.mean()-harm.mean()),
                     fix_f1=c[fix].sum(), harm_f1=c[harm].sum(), other_f1=c[~fix & ~harm].sum(),
                     net_f1=c.sum(), from_ls_right=c[ok["ls"]].sum(), from_ls_wrong=c[~ok["ls"]].sum())
        changes.append(dict(**meta, pair=f"{new}-{old}", **value))

    # Group membership depends on the held teachers, never on the students being compared.
    rescue = ok["Tcnn6"] & ~ok["Tcnn3"]
    reverse = ok["Tcnn3"] & ~ok["Tcnn6"]
    for group, take in [("rescue", rescue), ("reverse", reverse), ("both", ok["Tcnn6"] & ok["Tcnn3"]),
                        ("neither", ~ok["Tcnn6"] & ~ok["Tcnn3"])]:
        rv = pred["Tcnn3"] if group == "rescue" else pred["Tcnn6"]
        row = dict(**meta, group=group, weight=take.mean())
        for m in ARMS:
            row[m] = (take & ok[m]).mean()
        for m in ("cnn", "global"):
            a, b = m+"3", m+"6"
            # On rescue, old rival = the mistaken 3-axis teacher prediction.
            z = np.log(prob[b])-np.log(prob[a])
            dz = z[i, y] - z[i, rv]
            row[m+"_margin"] = (dz*take).mean()
            row[m+"_up"] = (take & (dz > 0)).mean()
            row[m+"_fix"] = (take & ok[b] & ~ok[a]).mean()
            row[m+"_harm"] = (take & ~ok[b] & ok[a]).mean()
        groups.append(row)


def contrasts(wide):
    out = {a+"-"+b: wide[a]-wide[b] for a, b in [
        ("direct","ls"), ("Ttree6","Ttree3"), ("Tcnn6","Tcnn3"), ("Tcnn6","ls"),
        ("tree6","tree3"), ("cnn6","cnn3"), ("global6","global3"),
        ("cnn6","tree6"), ("cnn3","tree3"), ("global6","cnn6"),
        ("tree3","ls"), ("tree6","ls"), ("cnn3","ls"), ("cnn6","ls"),
        ("global3","ls"), ("global6","ls")]}
    out["change_teacher"] = out["cnn6-cnn3"] - out["tree6-tree3"]
    out["remove_group"] = out["global6-global3"] - out["cnn6-cnn3"]
    return pd.DataFrame(out)


def estimate(panel, *, access=False):
    res = []
    rng = np.random.default_rng(1226)
    for (ds, view), t in panel.groupby(PANEL):
        if access:
            d = t.set_index(KEY[2:])[["target_s3","target_sd","target_s6","interaction",
                                      "matched_interaction","input_t6","input_t3",
                                      "s3t6_vs_ls","s6t6_vs_direct","s6t6_vs_sdt6","sdls_vs_ls"]]
        else:
            d = contrasts(t.pivot(index=KEY[2:], columns="arm", values="f1"))
        a = d.groupby("person").mean()
        boot = rng.integers(len(a), size=(20000, len(a)))
        for col in d:
            x = a[col].to_numpy()
            lo, hi = np.quantile(x[boot].mean(1), [.025, .975])
            s = d[col].groupby("seed").mean()
            f = d[col].groupby("fold").mean()
            res.append(dict(dataset=ds, view=view, contrast=col, mean=x.mean(), lo=lo, hi=hi,
                            median=np.median(x), n=len(x), up=(x>0).sum(), down=(x<0).sum(),
                            folds_up=(f>0).sum(), seeds_up=(s>0).sum(), first2=s.iloc[:2].mean(),
                            last4=s.iloc[2:].mean(), seed_min=s.min(), seed_max=s.max()))
    return pd.DataFrame(res)


def collect(ds, view, seeds=SEEDS):
    folder = CACHE / f"{ds}_{view}"
    scores, changes, groups, curves, effects, members = [], [], [], [], [], []
    labels = {}
    for s in seeds:
        teacher = pd.read_csv(folder / f"teacher_{s}.csv")
        assert len(teacher) == 36
        curves.append(teacher.assign(dataset=ds, view=view, seed=s, fold=-1))
        for h in range(4):
            tag = f"{s}_{h}"
            for rows, prefix in [(curves, "curves"), (members, "members"), (effects, "effects")]:
                rows.append(pd.read_csv(folder / f"{prefix}_{tag}.csv").assign(
                    dataset=ds, view=view, seed=s, fold=h))
            for key, y, row, p in subjects(ds, view, h, s, folder / f"test_{tag}.npz"):
                ids = np.c_[row, y, np.full(len(y), h)]
                np.testing.assert_array_equal(labels.setdefault(key["person"], ids), ids)
                account(key, y, p, scores, changes, groups)
    assert len(labels) == DATA[ds][0] and sum(map(len, labels.values())) == DATA[ds][1]
    results = pd.DataFrame(scores)
    assert len(results) == len(labels)*len(seeds)*12
    check = results[results.arm.isin(ARMS)].groupby(["fold", "seed", "arm"]).f1.mean()
    log = pd.concat(curves).query("step==600 and fold>=0").set_index(["fold","seed","arm"])
    np.testing.assert_allclose(check, log.loc[check.index, "held_f1"], rtol=0, atol=1e-8)
    return labels, [results, pd.DataFrame(changes), pd.DataFrame(groups), pd.concat(curves),
                    pd.concat(effects), pd.concat(members)]


def summarize(panel, changes, groups, curves, effects, members):
    def mean(x, *more):
        return x.groupby(PANEL+list(more), sort=False).mean(numeric_only=True).reset_index()

    # Equal person weight. For conditional outcomes divide by the matching opportunity mass.
    actions = []
    for ds in panel.dataset.unique():
        names = DATA[ds][2]
        for col in names.split()+["f1"]:
            w = panel[panel.dataset == ds].pivot(index=KEY, columns="arm", values=col)
            x = contrasts(w).groupby(PANEL).mean().reset_index()
            x["action"] = col
            actions.append(x)
    cond = mean(groups.drop(columns=KEY[2:]), "group")
    cols = cond.columns[4:]
    cond[cols] = cond[cols].div(cond.weight, axis=0)
    assert np.allclose(cond.groupby(PANEL).weight.sum(), 1)
    curves["arm"] = curves.arm.str.replace(r"^(cnn[36])_\d\d$", r"T\1", regex=True)
    assert members.mean_error.max() < 1e-7
    summary = dict(
        people=panel, effects=estimate(panel),
        scores=mean(panel[PANEL+["arm","f1","acc","nll"]], "arm"),
        actions=pd.concat(actions), outcomes=mean(changes.drop(columns=KEY[2:]), "pair"),
        teacher_groups=cond, progress=mean(curves.drop(columns=["fold","seed"]), "arm", "step"),
        signal=mean(effects.drop(columns=["fold","seed"]), "arm", "group"),
        teachers=mean(members.drop(columns=["fold","seed"]), "arm"))
    return summary


def mimic(ds, seeds=SEEDS, *, capacity=True):
    runs = CACHE / f"{ds}_mimic"
    rows, margins, actions = [], [], []
    stable = {}
    for s in seeds:
        for h in range(4):
            tag = f"{s}_{h}"
            audit = pd.read_csv(runs/f"margins_{tag}.csv")
            margins.append(audit.assign(dataset=ds, seed=s, fold=h))
            q = audit.set_index("arm").target_margin
            main = pd.read_csv(CACHE/f"{ds}_body"/f"effects_{tag}.csv")
            delta = main[main.group=="rescue"].set_index("arm").target_margin
            for family in ("cnn", "global"):
                assert abs(q[family+"6"]-q[family+"3"]-delta[family]) < 1e-7
            if capacity:
                paired = pd.read_csv(CACHE/f"{ds}_capacity"/f"margins_{tag}.csv")
                pd.testing.assert_frame_equal(audit, paired, check_exact=True)
            with np.load(runs/f"test_{tag}.npz", allow_pickle=False) as z:
                with np.load(CACHE/f"{ds}_body"/f"test_{tag}.npz", allow_pickle=False) as ref:
                    for name in ("Tcnn3", "Tcnn6", "row", "person", "y"):
                        np.testing.assert_array_equal(z[name], ref[name])
                    p = {k: softmax(ref[k].astype(float), 1) for k in ("ls", "direct")}
                p.update({k:softmax(z[k].astype(float), 1) for k in ("s3t3", "s3t6", "s6t3", "s6t6")})
                if capacity:
                    with np.load(CACHE/f"{ds}_capacity"/f"test_{tag}.npz", allow_pickle=False) as cap:
                        for name in ("Tcnn3", "Tcnn6", "row", "person", "y"):
                            np.testing.assert_array_equal(z[name], cap[name])
                        p.update({k:softmax(cap[k].astype(float), 1) for k in ("sdt3", "sdt6", "sdls")})
                people, truth = z["person"], z["y"]
                a, b = z["Tcnn3"].astype(float), z["Tcnn6"].astype(float)
            for person in np.unique(people):
                use = people == person
                y = truth[use]
                out = dict(dataset=ds, person=person, fold=h, seed=s)
                rescue = (a[use].argmax(1) != y) & (b[use].argmax(1) == y)
                out["rescue"] = rescue.mean()
                by_class = {}
                for name, probs in p.items():
                    cat = probs[use].argmax(1)
                    by_class[name] = f1(y, cat)
                    out[name] = by_class[name].mean()
                    out["correct_"+name] = (rescue & (cat == y)).mean()
                actions.append(pd.DataFrame(by_class).assign(dataset=ds, action=DATA[ds][2].split()))
                signal = b[use] - a[use]
                means = np.stack([signal[y == c].mean(0) for c in range(6)])[y]
                # Same row order across seeds is checked in collect(). Average before squaring.
                centered = {"energy": signal-means}
                out["energy"] = np.square(signal).sum(1).mean()
                out["within_energy"] = np.square(signal-means).sum(1).mean()
                for axis in (("s3", "s6", "sd") if capacity else ("s3", "s6")):
                    delta = p[axis+"t6"][use] - p[axis+"t3"][use]
                    residual = delta - signal
                    center = np.stack([residual[y == c].mean(0) for c in range(6)])[y]
                    out["error_"+axis] = np.square(residual).sum(1).mean()
                    out["within_error_"+axis] = np.square(residual-center).sum(1).mean()
                    out["within_response_"+axis] = np.square(residual-center+signal-means).sum(1).mean()
                    centered["error_"+axis] = residual-center
                    out["target_"+axis] = out[axis+"t6"] - out[axis+"t3"]
                out["interaction"] = out["target_s6"] - out["target_s3"]
                out["input_t6"] = out["s6t6"] - out["s3t6"]
                out["input_t3"] = out["s6t3"] - out["s3t3"]
                out["s3t6_vs_ls"] = out["s3t6"] - out["ls"]
                out["s6t6_vs_direct"] = out["s6t6"] - out["direct"]
                if capacity:
                    out["matched_interaction"] = out["target_s6"] - out["target_sd"]
                    out["s6t6_vs_sdt6"] = out["s6t6"] - out["sdt6"]
                    out["sdls_vs_ls"] = out["sdls"] - out["ls"]
                assert abs(out["interaction"] - out["input_t6"] + out["input_t3"]) < 1e-9
                for k, value in centered.items():
                    key = (person, k)
                    stable[key] = stable.get(key, 0) + value/len(seeds)
                rows.append(out)
    frame = pd.DataFrame(rows)
    for k in centered:
        frame["stable_"+k] = frame.person.map({u: np.square(v).sum(1).mean()
                                             for (u, name), v in stable.items() if name == k})
    assert len(frame) == DATA[ds][0] * len(seeds)
    acts = pd.concat(actions).groupby(["dataset","action"], sort=False).mean().reset_index()
    return frame, pd.concat(margins), acts


def access_results(frame):
    means = frame.drop(columns=["seed", "person", "fold"]).groupby("dataset").mean()
    for col in means:
        if col.startswith("correct_"):
            means[col] = means[col]/means.rescue
    axes = ("s3", "s6", "sd") if "target_sd" in means else ("s3", "s6")
    for name in ["energy", *["error_"+axis for axis in axes]]:
        means["group_"+name] = means[name] - means["within_"+name]
        assert means["group_"+name].min() >= 0
    for prefix in ("", "group_", "within_", "stable_"):
        for a in axes:
            means[prefix+"reduction_"+a] = 1 - means[prefix+"error_"+a]/means[prefix+"energy"]
    # Best single positive rescaling on the same held data, only to rule out a scale mismatch.
    for a in axes:
        yy, xx = means.within_energy, means["within_response_"+a]
        xy = (yy + xx - means["within_error_"+a])/2
        means["within_best_scale_"+a] = np.maximum(xy, 0)**2 / (xx*yy)
        assert means["within_best_scale_"+a].between(0, 1).all()
    return means.reset_index()


if __name__ == "__main__":
    tables = []
    for ds in DATA:
        labels, body = collect(ds, "body")
        other, total = collect(ds, "total")
        for person in labels:
            np.testing.assert_array_equal(labels[person], other[person])
        tables.extend([body, total])
    out = summarize(*(pd.concat(frames, ignore_index=True) for frames in zip(*tables)))
    access, margins, acts = [pd.concat(x, ignore_index=True) for x in zip(*(mimic(ds) for ds in DATA))]
    out.update(access_people=access, access=access_results(access),
               access_actions=acts,
               access_effects=estimate(access.assign(view="body"), access=True),
               margins=margins.groupby(['dataset', 'arm'])[['target_margin', 'above_ls']].mean().reset_index())
    OUT.mkdir(exist_ok=True)
    for name, table in out.items():
        suffix = ".csv.gz" if name.endswith("people") else ".csv"
        table.to_csv(OUT / (name+suffix), index=False, float_format="%.8f")
    print(out["effects"].query("contrast in ['cnn6-cnn3','cnn6-ls','change_teacher','remove_group']")
          .round(3).to_string(index=False))
