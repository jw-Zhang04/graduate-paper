"""Read OAID predictions as data, then compare teacher increments on the same held windows."""
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.linalg import helmert

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[3] / "archives/HAR_20261226/matched_cnn"
SEEDS = (9101, 9102, 9103, 9201, 9202, 9203)
ARMS = "CE LS10 KD6 DoseKD3 DoseKD6 AuxRaw OAID AuxShuffle AuxPhysics Aux3".split()
KEY = ["ds", "fold", "seed", "person"]
BASE = "mechanism_method_research/results/"


def training_mix(f, ds, fold):
    # Equal weights for each training person x true class, before minibatch sampling.
    p, y = f["train_people"], f["train_y"]
    a, b = f["proj"].astype(float), f["shuffle"].astype(float)
    raw, proj = f["train_delta"], f["train_proj"]
    groups = []
    for who in np.unique(p):
        for c in range(6):
            i = (p == who) & (y == c)
            np.testing.assert_allclose(a[i].mean(0), b[i].mean(0), atol=1e-8)
            groups.append([np.mean(a[i]**2), np.mean(a[i].mean(0)**2), np.mean(a[i]*b[i]),
                           np.mean(raw[i]**2), np.mean((raw[i]-proj[i])**2),
                           raw[i].var(0).mean(), (raw[i]-proj[i]).var(0).mean()])
    e, avg, ip, v, error, w, within = np.mean(groups,axis=0)
    np.testing.assert_allclose(e,1,atol=1e-6)
    return dict(ds=ds,fold=fold,mean_energy_share=avg/e,shuffle_cosine=ip/e,
                oof_gain=1-error/v,within_oof_gain=1-within/w)


def targets(z, ds, fold):
    name = BASE + f"{ds}_h{fold}"
    with np.load(BytesIO(z.read(name+"_targets.npz")), allow_pickle=False) as f:
        users = f["held_people"]
        train = f["train_people"]
        assert set(users).isdisjoint(train)
        meta = json.loads(z.read(name+"_meta.json"))
        assert len(meta["groups"]) == 6
        for group in meta["groups"]:
            u = set(train[f["mini"] == group["group"]])
            assert u == set(group["people"]) and set(train)-u == set(group["projector_people"])
            assert set(users) == set(group["outer"])
        q3, q6 = f["he_teacher3"], f["he_teacher6"]
        np.testing.assert_allclose(f["he_delta"] @ helmert(6), q6-q3, atol=1e-12)
        return users, f["held_y"], f["held_rows"], q3, q6, f["he_proj"] @ helmert(6), training_mix(f,ds,fold)


def evaluate(z):
    metrics, outcomes, signals, training = [], [], [], []
    for ds, split, size, n in [("UCI", 3, 5902, 17), ("MOT", 4, 10709, 24)]:
        people, rows = set(), set()
        for fold in range(4):
            pid, y, ix, q3, q6, proj, info = targets(z, ds, fold)
            training.append(info)
            assert people.isdisjoint(pid) and rows.isdisjoint(ix) and len(set(ix)) == len(ix)
            people.update(pid)
            rows.update(ix)
            rescue = (q3.argmax(1) != y) & (q6.argmax(1) == y)
            refs = {"OAID_tree": q6-q3, "local_tree": np.zeros_like(proj), "local_cnn": np.zeros_like(proj)}
            for seed in SEEDS:
                name = BASE + f"{ds}_h{fold}_s{seed}"
                meta = json.loads(z.read(name+"_done.json"))
                assert meta["steps"] == 600 and meta["arms"] == ARMS
                assert name+"_states.pt" in z.namelist()
                local = CACHE/f"{ds}_body/test_{seed}_{fold}.npz"
                with np.load(local, allow_pickle=False) as m, np.load(BytesIO(z.read(name+".npz")), allow_pickle=False) as t:
                    for key, check in (("row",ix), ("person",pid), ("y",y)):
                        for data in (t,m):
                            np.testing.assert_array_equal(data[key], check)
                    for kind in ("tree", "cnn"):
                        refs["local_"+kind] += (m[f"T{kind}6"].astype(float)-m[f"T{kind}3"])/len(SEEDS)
                    pred = {arm:t[arm].argmax(1) for arm in ARMS}
                    logits = t["LS10"].copy()
                ls = pred["LS10"] == y
                idx = np.arange(len(pid))
                logits[idx,y] = -np.inf
                rival = logits.argmax(1)
                def margin(v):
                    return v[idx,y] - v[idx,rival]
                dm, pm = margin(q6-q3), margin(proj)
                for p in np.unique(pid):
                    use = pid == p
                    key = dict(ds=ds, fold=fold, seed=seed, person=p)
                    labels = y[use]
                    for arm, guess in pred.items():
                        mat = np.bincount(6*labels + guess[use], minlength=36).reshape(6,6)
                        f = 200*mat.diagonal()/(mat.sum(0)+mat.sum(1))
                        metrics.append(dict(**key, arm=arm, F1=f.mean(), dynamic=f[:split].mean(), static=f[split:].mean()))
                        if arm == "LS10":
                            continue
                        good = guess == y
                        change = good.astype(float)-ls
                        outcomes.append(dict(**key, arm=arm, rescue=rescue[use].mean(),
                            already=(ls & rescue)[use].mean(), fix=(good & ~ls)[use].mean(),
                            harm=(~good & ls)[use].mean(), on_rescue=(change*rescue)[use].mean(),
                            elsewhere=(change*~rescue)[use].mean(), net=change[use].mean(),
                            wrong=(~ls)[use].mean(), raw_up=((dm>0) & ~ls)[use].mean(),
                            proj_up=((pm>0) & ~ls)[use].mean()))
            for p in np.unique(pid):
                for c in range(6):
                    take = (pid == p) & (y == c)
                    assert take.any()
                    for ref, delta in refs.items():
                        x, b = delta[take], proj[take]
                        signals.append((ds,ref,p,c,x.mean(0),b.mean(0),moments(x,b)))
        assert (len(people), len(rows)) == (n,size)
    m = pd.DataFrame(metrics).set_index(KEY+["arm"]).sort_index()
    assert len(m) == 2460 and m.index.is_unique
    orig = pd.read_csv(BytesIO(z.read(BASE+"all_people.csv.gz")), compression="gzip").set_index(KEY+["arm"]).sort_index()
    pd.testing.assert_index_equal(m.index,orig.index)
    err = (orig[m.columns]-m).abs().max().max()
    assert err < 1e-6
    print(f"480 models, {len(m)} subject scores, max F1/group discrepancy {err:.3g}")
    return m, pd.DataFrame(outcomes), pd.DataFrame(signals,columns=["ds","ref","person","activity","x","b","total"]), pd.DataFrame(training)


def moments(x,b):
    return np.array([(x*x).sum(-1).mean(), (b*b).sum(-1).mean(), (x*b).sum(-1).mean()])


def components(data):
    for (ds,ref), g in data.groupby(["ds","ref"]):
        g = g.sort_values(["person","activity"])
        x,b = (np.stack(g[key]).reshape(-1,6,6) for key in ("x","b"))
        total = np.stack(g.total).mean(0)
        avg = moments(x,b)
        classes = moments(x.mean(0),b.mean(0))
        people = moments(x-x.mean(0),b-b.mean(0))
        np.testing.assert_allclose(classes+people,avg,atol=1e-12)
        for label, (v,u,uv) in [("all",total),("class",classes),("person_given_class",people),("window",total-avg)]:
            reduction = 2*uv-u
            yield dict(ds=ds,ref=ref,part=label,energy=v,predicted=u,reduction=reduction,
                       gain=reduction/v,cosine=uv/np.sqrt(v*u),share=reduction/(2*total[2]-total[1]))


def pairs(m):
    for ds,t in m.groupby(level="ds"):
        for phase,seeds in (("first",SEEDS[:2]),("repeat",SEEDS[2:]),("all",SEEDS)):
            a = t[t.index.get_level_values("seed").isin(seeds)]
            for arm in ARMS:
                if arm == "OAID":
                    continue
                d = a.xs("OAID",level="arm") - a.xs(arm,level="arm")
                pp = d.groupby(level="person").mean()
                rng = np.random.default_rng(12262026)
                draws = rng.integers(len(pp),size=(10000,len(pp)))
                for metric, vals in pp.items():
                    lo,hi = np.quantile(vals.to_numpy()[draws].mean(1),[.025,.975])
                    yield dict(ds=ds,phase=phase,baseline=arm,metric=metric,delta=vals.mean(),
                               lo=lo,hi=hi,up=(vals>0).sum(),n=len(pp))


def decisions(table):
    for (ds,arm), group in table.groupby(["ds","arm"]):
        d = group.groupby("person").mean(numeric_only=True)
        np.testing.assert_allclose(d.net,d.fix-d.harm,atol=1e-12)
        np.testing.assert_allclose(d.net,d.on_rescue+d.elsewhere,atol=1e-12)
        b = d.mean()
        draws = np.random.default_rng(12262026).integers(len(d),size=(10000,len(d)))
        lo,hi = np.quantile(d.on_rescue.to_numpy()[draws].mean(1),[.025,.975])
        yield dict(ds=ds,arm=arm,fix=100*b.fix,harm=100*b.harm,net=100*b.net,
                   rescue=100*b.rescue,ls_accuracy_on_rescue=100*b.already/b.rescue,
                   net_on_rescue=100*b.on_rescue,lo=100*lo,hi=100*hi,net_elsewhere=100*b.elsewhere,
                   raw_up_on_ls_errors=100*b.raw_up/b.wrong,proj_up_on_ls_errors=100*b.proj_up/b.wrong)


def by_person(signals, outcomes):
    group = ["ds","person"]
    r = outcomes.query("arm=='OAID'").groupby(group)[["wrong","raw_up","proj_up","on_rescue"]].mean()
    for key in ["raw_up","proj_up"]:
        r[key] = r[key]/r.wrong
    for (ds,ref,p), g in signals.groupby(["ds","ref","person"]):
        v,u,uv = np.stack(g.total).mean(0)
        r.loc[(ds,p),ref+"_gain"] = (2*uv-u)/v
    assert r.shape == (41,7) and np.isfinite(r.values).all()
    return r.reset_index()


if __name__ == "__main__":
    with ZipFile(sys.argv[1]) as z:
        scores, outcomes, signals, training = evaluate(z)
        comp = pd.DataFrame(components(signals))
        screen = pd.read_csv(BytesIO(z.read(BASE+"screen_summary.csv")))
        for part,ctr in [("all","raw"),("window","within")]:
            observed = comp.query("part==@part and ref=='OAID_tree'").set_index("ds").gain
            expected = screen.query("family=='all' and center==@ctr").set_index("ds").gain
            np.testing.assert_allclose(observed,expected.loc[observed.index],atol=1e-8)
    for name, data in [("components",comp),("training",training),("people",by_person(signals,outcomes)),
                       ("comparisons",pd.DataFrame(pairs(scores))),
                       ("decisions",pd.DataFrame(decisions(outcomes)))]:
        data.to_csv(HERE/(name+".csv"),index=False,float_format="%.10g")
