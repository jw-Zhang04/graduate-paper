"""Separate the effect of the target, input and distribution of predicted classes."""
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax

from assess import CACHE, DATA, OUT, SEEDS, f1

AXES = ("s3", "sd", "s6")
MODES = ("soft", "mix", "global", "cnn")


def read(folder, tag):
    with np.load(folder/f"test_{tag}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def scores(ds, s, h):
    tag = f"{s}_{h}"
    main, mimic, cap, cross = [read(CACHE/f"{ds}_{arm}", tag)
                               for arm in ("body", "mimic", "capacity", "cross")]
    for other in (mimic, cap, cross):
        for field in ("person", "row", "y"):
            np.testing.assert_array_equal(main[field], other[field])
    full = {("s3","ls"):main["ls"], ("sd","ls"):cap["sdls"], ("s6","ls"):main["direct"]}
    for ax in AXES:
        for t in "36":
            full[ax,"soft"+t] = (cap if ax=="sd" else mimic)[ax+"t"+t]
            for mode in ("mix", "global", "cnn"):
                key = mode+t
                full[ax,key] = main[key] if ax=="s3" and mode!="mix" else cross[ax+"_"+key]
    if ds == "MOT":
        for key in ("ls", "soft3", "soft6"):
            full["shift",key] = cross["shift_"+key]
    curves = pd.read_csv(CACHE/f"{ds}_cross"/f"curves_{tag}.csv").query("step==600").set_index("arm")
    assert len(curves) == len(cross)-3
    for key in curves.index:
        z = full[tuple(key.split("_"))]
        y = main["y"]
        point = [f1(y[main["person"]==p], z[main["person"]==p].argmax(1)).mean()
                 for p in np.unique(main["person"])]
        assert abs(np.mean(point) - curves.loc[key,"held_f1"]) < 1e-8
    return main, full


def fixed(logits, quota):
    slots = np.repeat(np.arange(6), quota)
    _, cols = linear_sum_assignment(logits[:, slots].astype(float), maximize=True)
    assigned = slots[cols]
    np.testing.assert_array_equal(np.bincount(assigned, minlength=6), quota)
    return assigned


def ledger(y, old, new, anchor, quota):
    # At a common quota TP is the only variable in each class F1.
    w = (200 / 6) / (np.bincount(y, minlength=6) + quota)[y]
    right = anchor == y
    a, b = old == y, new == y
    val = dict(repair3=w[a & ~right].sum(), loss3=w[~a & right].sum(),
               repair6=w[b & ~right].sum(), loss6=w[~b & right].sum(),
               extra=w[~right & b & ~a].sum(), lost=w[~right & a & ~b].sum(),
               restored=w[right & b & ~a].sum(), broken=w[right & a & ~b].sum())
    val["new_net"] = val["extra"] - val["lost"]
    val["protection_net"] = val["restored"] - val["broken"]
    val["F3"], val["F6"] = f1(y, old).mean(), f1(y, new).mean()
    val["delta"] = val["F6"] - val["F3"]
    val["vs_anchor"] = val["F6"] - f1(y, anchor).mean()
    assert abs(val["delta"] - val["new_net"] - val["protection_net"]) < 1e-9
    assert abs(val["vs_anchor"] - val["repair6"] + val["loss6"]) < 1e-9
    return val


def centered(values, groups):
    return values - np.stack([values[groups==c].mean(0) for c in range(groups.max()+1)])[groups]


def geometry(teacher, student, group):
    # Distinct training seeds in each inner product. The rows stay paired by subject and window.
    v, d = teacher.copy(), student.copy()
    if group is not None:
        v = np.stack([centered(t, group) for t in v])
        d = np.stack([centered(t, group) for t in d])

    def energy(t):
        return np.mean([np.sum(t[i]*t[j], axis=1).mean() for i, j in combinations(range(len(t)), 2)])

    return energy(v), energy(v-d)


def windows(ds, h, table, results, ledgers, geo):
    seeds = [scores(ds, s, h) for s in SEEDS]
    main = seeds[0][0]
    for others, _ in seeds[1:]:
        for k in ("row","person","y"):
            np.testing.assert_array_equal(main[k], others[k])
    for person in np.unique(main["person"]):
        ix = main["person"] == person
        y = main["y"][ix]
        meta = dict(dataset=ds, person=person, fold=h)
        levels = {"whole":None, "within":y}
        if ds == "MOT":
            info = table.loc[main["row"][ix]]
            np.testing.assert_array_equal(info.y, y)
            assert (info.person == person).all()
            assert info.groupby("trial").start.apply(lambda s:s.sort_values().diff().min()).min() >= 100
            levels["trial"] = pd.factorize(info.trial)[0]
        teacher = np.stack([t["Tcnn6"][ix].astype(float)-t["Tcnn3"][ix] for t, _ in seeds])
        pred = [{k:v[ix].astype(float) for k, v in z.items()} for _, z in seeds]
        for n, z in enumerate(pred):
            anchor = z["s3","ls"].argmax(1)
            quota = np.bincount(anchor, minlength=6)
            q6 = np.bincount(z["s6","ls"].argmax(1), minlength=6)
            reference6 = fixed(z["s3","ls"], q6)
            # Use the other five LS models at the same quota to assess reference dependence.
            reference = fixed(np.mean([p["s3","ls"] for i,p in enumerate(pred) if i!=n], axis=0), quota)
            for ax in AXES+(("shift",) if ds=="MOT" else ()):
                base = f1(y, z[ax,"ls"].argmax(1)).mean()
                for mode in (("soft",) if ax=="shift" else MODES):
                    a, b = [z[ax,mode+t] for t in "36"]
                    a3, a6 = [f1(y, v.argmax(1)).mean() for v in (a,b)]
                    target = dict(**meta, seed=SEEDS[n], input=ax, mode=mode)
                    results.append(dict(**target, F3=a3, F6=a6, baseline=base,
                                        delta=a6-a3, vs_ls=a6-base, three_vs_ls=a3-base))
                    if mode not in ("soft", "cnn"):
                        continue
                    old, new = fixed(a, quota), fixed(b, quota)
                    val = ledger(y, old, new, anchor, quota)
                    val["quota_shift"] = (a6-val["F6"]) - (a3-val["F3"])
                    val["quota6"] = a6-val["F6"]
                    assert abs(a6-a3-val["quota_shift"]-val["new_net"]-val["protection_net"]) < 1e-9
                    assert abs(a6-f1(y,anchor).mean()-val["quota6"]-val["repair6"]+val["loss6"]) < 1e-9
                    alt = ledger(y, old, new, reference, quota)
                    alt6 = ledger(y, fixed(a, q6), fixed(b, q6), reference6, q6)
                    ledgers.append(dict(**target, **val, other_new=alt["new_net"],
                                        other_protection=alt["protection_net"], q6_delta=alt6["delta"],
                                        q6_new=alt6["new_net"], q6_protection=alt6["protection_net"]))
        for ax in AXES+(("shift",) if ds=="MOT" else ()):
            change = np.stack([softmax(z[ax,"soft6"],1)-softmax(z[ax,"soft3"],1) for z in pred])
            for key, groups in levels.items():
                t, mse = geometry(teacher, change, groups)
                geo.append(dict(**meta, input=ax, component=key, energy=t, error=mse))


def intervals(frame, columns):
    people = frame.groupby("person")[columns].mean()
    ids = np.random.default_rng(1226).integers(len(people), size=(20000,len(people)))
    for key in columns:
        p = people[key].values
        lo, hi = np.quantile(p[ids].mean(1), [.025,.975])
        yield dict(metric=key, mean=p.mean(), lo=lo, hi=hi, n=len(p), up=(p>0).sum(),
                   seeds_up=(frame.groupby("seed")[key].mean()>0).sum(),
                   folds_up=(frame.groupby("fold")[key].mean()>0).sum())


def summarize(raw, fixed_q):
    rows, matched = [], []
    for name, frame, cols in [("natural", raw, ["delta","vs_ls","three_vs_ls"]),
                              ("common_ls", fixed_q, ["delta","vs_anchor","quota_shift","new_net","protection_net",
                                                       "other_new","other_protection"])]:
        for (ds, mode, axis), sub in frame.groupby(["dataset","mode","input"]):
            for r in intervals(sub, cols):
                rows.append(dict(dataset=ds, quota=name, mode=mode, input=axis, **r))
        for (ds, mode), sub in frame.groupby(["dataset","mode"]):
            w = sub.pivot(index=["person","fold","seed"], columns="input", values="delta")
            pairs = {"s6_minus_sd":w.s6-w.sd}
            if "shift" in w:
                pairs["s6_minus_shift"] = w.s6-w["shift"]
            for r in intervals(pd.DataFrame(pairs).reset_index(), list(pairs)):
                matched.append(dict(dataset=ds, quota=name, mode=mode, **r))
        # Test the change in the interaction itself, keeping each person-fold-seed paired.
        for ds, sub in frame.groupby("dataset"):
            table = sub.pivot(index=["person","fold","seed"], columns=["mode","input"], values="delta")
            paths = {m: table[m,"s6"]-table[m,"sd"] for m in sub["mode"].unique()}
            contrasts = {"soft_minus_P2": paths["soft"]-paths["cnn"]}
            if name == "natural":
                contrasts.update(soft_minus_mix=paths["soft"]-paths["mix"],
                                 mix_minus_global=paths["mix"]-paths["global"],
                                 global_minus_P2=paths["global"]-paths["cnn"])
            for r in intervals(pd.DataFrame(contrasts).reset_index(), list(contrasts)):
                matched.append(dict(dataset=ds, quota=name, mode="paired", **r))
        metrics = ["F6","F3","baseline"] if name=="natural" else [
            "F6","F3","new_net","protection_net","other_new","other_protection","q6_delta","q6_new","q6_protection"]
        for ds, sub in frame[frame["mode"]=="soft"].groupby("dataset"):
            t = sub.set_index(["person","fold","seed","input"])[metrics]
            for ref in (("sd","shift") if ds=="MOT" else ("sd",)):
                paired = t.xs("s6",level="input")-t.xs(ref,level="input")
                for r in intervals(paired.reset_index(), metrics):
                    matched.append(dict(dataset=ds, quota=name, mode="sync_minus_"+ref, **r))
    return pd.DataFrame(rows), pd.DataFrame(matched)


def verify_dot(ledger, geom):
    dot = Path(__file__).resolve().parents[2]/"local_continuation_20261226"
    if not dot.exists():
        return
    both = pd.read_csv(dot/"math_ot_audit/outputs/common_quota_people.csv").query("mode=='logit'")
    old = both.query("anchor=='ls'").set_index(["dataset","person","seed"]).sort_index()
    other = both.query("anchor=='direct'").set_index(old.index.names).sort_index()
    for a in AXES:
        x = ledger[(ledger.input==a) & (ledger["mode"]=="soft")].set_index(old.index.names).sort_index()
        np.testing.assert_allclose(x[["F3","F6"]], old[[a+"t3",a+"t6"]], atol=1e-7, rtol=0)
        np.testing.assert_allclose(x["q6_delta"], other["delta_"+a], atol=1e-7, rtol=0)
    r = pd.read_csv(dot/"outputs/geometry_summary.csv").query(
        "weighting=='window' and pairing=='cross' and component=='within'").set_index(["dataset","metric"])
    mot = pd.read_csv(dot/"outputs/trial_summary.csv").query(
        "subset=='all' and component=='within_trial'").set_index("metric")
    for ds in DATA:
        for axis in AXES:
            np.testing.assert_allclose(geom.loc[(ds,axis,"within"), "gain"], r.loc[(ds,"gain_"+axis),"value"],
                                       atol=1e-7, rtol=0)
            if ds == "MOT":
                np.testing.assert_allclose(geom.loc[(ds,axis,"trial"), "gain"], mot.loc["gain_"+axis,"value"],
                                           atol=1e-7, rtol=0)
    print("Verified dot: 1476 common-quota F1 scores and stable within-class/recording responses.")


if __name__ == "__main__":
    raw, ledgers, geo, signals = [], [], [], []
    mot = pd.read_csv(Path(__file__).resolve().parents[2]/"selection/results/MOT/train.csv.gz")
    for ds in DATA:
        for h in range(4):
            windows(ds, h, mot, raw, ledgers, geo)
            for s in SEEDS:
                signal = pd.read_csv(CACHE/f"{ds}_cross/signal_{s}_{h}.csv")
                signals.append(signal.assign(dataset=ds, seed=s, fold=h))
    r, f = pd.DataFrame(raw), pd.DataFrame(ledgers)
    assert len(r)==41*6*12+24*6 and len(f)==41*6*6+24*6
    means = pd.DataFrame(geo).groupby(["dataset","input","component"])[["energy","error"]].mean()
    means["gain"] = 1 - means.error/means.energy
    verify_dot(f, means)
    agg, diff = summarize(r, f)
    signal = pd.concat(signals).groupby(["dataset","mode","teacher"])[["wrong_mass","rescue_margin"]].mean()
    cols = ["dataset","mode","input"]
    save = {"targets":signal.reset_index(), "cross":r.drop(columns=["person","fold","seed"]).groupby(cols).mean().reset_index(),
            "reclassification":f.drop(columns=["person","fold","seed"]).groupby(cols).mean().reset_index(),
            "interaction":diff, "response":means.reset_index(), "cross_intervals":agg}
    OUT.mkdir(exist_ok=True)
    for name, df in save.items():
        df.to_csv(OUT/(name+".csv"), index=False, float_format="%.8f")
    print(diff.round(3).to_string(index=False))
