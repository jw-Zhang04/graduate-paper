"""Post hoc review of 7d3a564, using only repository predictions and targets."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import log_softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"selection"))
from cohorts import OUT, FOLDS, ce, teacher_dir
from menu import BASE, KD, supervision
from replay import project

DEST = HERE/"results"


def rivals(train, saved, h):
    # Rebuild the actual float32 targets, including the column rescaling in project().
    q = supervision(train, saved, (h,))
    ix = np.arange(len(train)), train.y.to_numpy()
    e, p = q["E2"].copy(), q["PG2"].copy()
    np.testing.assert_array_equal(e[ix], p[ix])
    group = train.groupby(["person","y"])
    err = pd.DataFrame(e.astype(float)-p-q["U2"]+q["G2"]).groupby(group.ngroup()).mean()
    assert err.abs().max().max() < 3e-7
    e[ix] = p[ix] = 0
    old, new = e == e.max(1,keepdims=True), p == p.max(1,keepdims=True)
    disjoint = ~(old & new).any(1)
    changed = e.argmax(1)!=p.argmax(1)
    tied = old.sum(1)>1
    assert np.all(~disjoint | changed)
    w = 1/group.person.transform("size").to_numpy()
    def pct(x):
        return 100*np.average(x, weights=w)
    return dict(argmax=pct(changed), original_tie=pct(tied), disjoint=pct(disjoint),
                shared_winner=pct(changed & ~disjoint), max_mean_error=err.abs().max().max())


def projection(g, q):
    # Reference model is common to the entire held-out fold. Only diagnostic.
    other = q.copy()
    y = g.y.to_numpy()
    other[np.arange(len(g)),y] = 0
    shared = np.empty_like(q)
    for label, part in g.groupby("y"):
        col = pd.DataFrame(other[part.index]).groupby(part.person.to_numpy()).mean().sum().to_numpy()
        i = part.index
        shared[i] = other[i].sum(1,keepdims=True)*(col/col.sum())
        shared[i,label] = q[i,label]
    return project(q, shared, g)


def credit(y, a, b, k):
    # Average the two orders of changing TP and reciprocal denominator.
    def counts(p):
        return np.bincount(p, minlength=k).astype(float)
    def terms(p):
        return counts(y[p==y]), counts(y)+counts(p)
    ta, sa = terms(a)
    tb, sb = terms(b)
    hit = (1/sa + 1/sb)[y]*((a==y).astype(int)-(b==y))
    cost = (ta+tb)/(sa*sb)
    points = (hit + cost[b] - cost[a])*100/k
    np.testing.assert_allclose(points.sum(), 200*(ta/sa-tb/sb).mean(), atol=1e-11, rtol=0)
    return points


def heldout(g, ref, ok, za, zb):
    y = g.y.to_numpy()
    a,b = za.argmax(1), zb.argmax(1)
    n,k = za.shape
    d = g[ok].reset_index(drop=True)
    q = ref[ok].astype(float)
    q /= q.sum(1,keepdims=True)
    pg = projection(d, q)
    groups = d.groupby(["person","y"])
    bmean = pd.DataFrame(q-pg).groupby(groups.ngroup()).transform("mean").to_numpy()
    dl = log_softmax(za[ok]/2,axis=1)-log_softmax(zb[ok]/2,axis=1)
    def dot(m):
        return (m*dl).sum(1)
    parts = pd.DataFrame(dict(K=dot(q), K_projected=dot(pg), B=dot(bmean), W=dot(q-pg-bmean)))
    users = parts.groupby([d.person,d.y]).mean().groupby("person").mean()
    np.testing.assert_allclose(users.K, users.K_projected+users.B+users.W, atol=1e-12, rtol=0)
    points = np.zeros(n)
    for u, part in g.groupby("person"):
        i = part.index
        points[i] = credit(y[i],a[i],b[i],k)
        users.loc[u,"delta_F1"] = points[i].sum()
    closer = np.full(n,"missing",dtype="U10")
    closer[ok] = np.where(parts.K>0, "closer", "no_gain")
    status = np.where(~ok,"missing",np.where(ref.argmax(1)==y,"right","wrong"))
    event = np.select([a==b,a==y,b==y],["same","fix","harm"],default="switch")
    # F1 denominators above always include windows without a valid offline reference.
    events = pd.DataFrame(dict(event=event,reference=status,kl=closer,n=1,points=points))
    for key in ("right","wrong","missing"):
        for side in (["missing"] if key=="missing" else ["closer","no_gain"]):
            contrib = events.points.where((status==key)&(closer==side),0)
            users["no_reference" if key=="missing" else key+"_"+side] = contrib.groupby(g.person).sum()
    users["all_closer"] = users.right_closer+users.wrong_closer
    users["all_no_gain"] = users.right_no_gain+users.wrong_no_gain
    np.testing.assert_allclose(users.all_closer+users.all_no_gain+users.no_reference,
                               users.delta_F1,atol=1e-10,rtol=0)
    return users.reset_index(), events.groupby(["event","reference","kl"])[["n","points"]].sum().reset_index()


def cross_record(ds, g, ref, dz):
    """Match the two sides by person. Compare with same-side alignment on identical actions."""
    rec,actions = ("trial",[0,1,2]) if ds=="MOT" else ("file",[2,3])
    rows = []
    for label in actions:
        people, qs, zs = [], [], []
        for u, part in g[g.y==label].groupby("person"):
            first = part[rec].isin(sorted(part[rec].unique())[::2])
            assert first.any() and (~first).any()
            sides = [part.index[first],part.index[~first]]
            people.append(u)
            qs.append([ref[i].mean(0) for i in sides])
            zs.append([dz[i].mean(0) for i in sides])
        q = np.array(qs)
        q[:,:,label] = 0
        pooled = q.sum(0)
        dev = q-q.sum(2,keepdims=True)*(pooled/pooled.sum(1,keepdims=True))
        np.testing.assert_allclose(dev.sum(0),0,atol=1e-12)
        z = np.array(zs)
        within = (dev*z).sum(2).mean(1)
        across = (dev*z[:,::-1]).sum(2).mean(1)
        rows.extend(zip(people,[label]*len(people),within,across))
    return pd.DataFrame(rows,columns=["person","y","same_side","other_side"])


def audit(ds, tables):
    root = OUT/ds
    train, test, inner = [pd.read_csv(root/(name+".csv.gz")) for name in ("train","evaluation","inner")]
    choices = pd.read_csv(root/"choices.csv").set_index(["h","policy"])
    with np.load(teacher_dir(ds)/"targets.npz") as saved:
        for h in FOLDS:
            tables["rivals"].append(dict(ds=ds,h=h,**rivals(train[train.fold!=h].reset_index(drop=True),saved,h)))
        if ds=="WISDM":
            with np.load(root/"ref_acc.npz") as z:
                ref,valid = z["reference"],z["valid"]
        else:
            assert (test.paired_row>=0).all()
            ref,valid = saved["reference"][test.paired_row],np.ones(len(test),bool)
    assert np.isfinite(ref[valid]).all()
    for h in FOLDS:
        mask = (test.fold==h).to_numpy()
        g = test[mask].reset_index(drop=True)
        part = inner[inner.h==h]
        assert set(g.person).isdisjoint(part.person)
        means = part.groupby("arm")[["F1","NLL"]].mean()
        union = list(dict.fromkeys(BASE+KD))
        assert len(union)==30
        selected = means.loc[union].sort_values(["F1","NLL"],ascending=[False,True]).index[0]
        baseline,teacher = [choices.loc[(h,p),"arm"] for p in ("baseline","teacher")]
        assert selected in (baseline,teacher)
        changes = []
        for seed in ce.SEEDS:
            with np.load(root/f"fold{h}_{seed}/scores.npz") as z:
                za,zb = z["E2"].astype(float),z["PG2"].astype(float)
                a,b = z[selected].argmax(1),z[baseline].argmax(1)
            users,events = heldout(g,ref[mask],valid[mask],za,zb)
            tables["heldout"].append(users.assign(ds=ds,h=h,seed=seed))
            tables["events"].append(events.assign(ds=ds))
            changes.append((za-zb)/2)
            for u, group in g.groupby("person"):
                i = group.index
                diff = credit(group.y.to_numpy(),a[i],b[i],za.shape[1]).sum()
                tables["union"].append(dict(ds=ds,h=h,person=u,seed=seed,baseline=baseline,
                                            teacher=teacher,union=selected,delta_F1=diff))
        if ds!="WISDM":
            q = ref[mask].astype(float)
            q /= q.sum(1,keepdims=True)
            pairs = cross_record(ds,g,q,np.mean(changes,axis=0))
            tables["recordings"].append(pairs.assign(ds=ds,h=h))


def summarize(ds, group):
    rng = np.random.default_rng(22122026)
    def weights(n):
        return rng.multinomial(n,np.full(n,1/n),size=25000)/n
    n = group.person.nunique()
    w, s = weights(n),weights(len(ce.SEEDS))
    for col in group.columns.drop(["person","ds","h","seed"]):
        x = group.pivot(index=["h","person"],columns="seed",values=col).to_numpy()
        assert x.shape==(n,len(ce.SEEDS)) and np.isfinite(x).all()
        lo,hi = np.percentile(((w@x)*s).sum(1),[2.5,97.5])
        yield dict(ds=ds,metric=col,mean=x.mean(),low=lo,high=hi,people=n,
                   up=(x.mean(1)>1e-10).sum(),down=(x.mean(1)<-1e-10).sum())


def main():
    tables = {k:[] for k in ("rivals","heldout","events","union","recordings")}
    for ds in ("KU","MOT","WISDM"):
        audit(ds,tables)
    for name, rows in tables.items():
        tables[name] = pd.DataFrame(rows) if isinstance(rows[0],dict) else pd.concat(rows,ignore_index=True)
    u = tables["heldout"]
    tables["summary"] = pd.DataFrame(row for ds,g in u.groupby("ds") for row in summarize(ds,g))
    idx = ["ds","h","person","seed"]
    t = pd.read_csv(OUT/"per_person.csv.gz").pivot(index=idx,columns="name",values=["KL","F1"])
    m = u.set_index(idx).sort_index()
    assert m.index.equals(t.index)
    np.testing.assert_allclose(m.K,t.KL.PG2-t.KL.E2,atol=1e-9,rtol=0)
    np.testing.assert_allclose(m.delta_F1,t.F1.E2-t.F1.PG2,atol=1e-9,rtol=0)
    e = tables["events"].groupby(["ds","event","reference","kl"])[["n","points"]].sum().reset_index()
    e.points /= e.ds.map(u.groupby("ds").size())
    np.testing.assert_allclose(e.groupby("ds").points.sum(),u.groupby("ds").delta_F1.mean(),atol=1e-10)
    tables["events"] = e
    DEST.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(DEST/(name+".csv"),index=False)
    print(tables["rivals"].groupby("ds").mean())
    print(u.groupby("ds")[["K","K_projected","B","W","delta_F1"]].mean())
    print(e.groupby(["ds","kl"]).points.sum().unstack())


if __name__ == "__main__":
    main()
