from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE/"results"
REVIEW = ROOT/"review_9b2d8d0"
sys.path.insert(0,str(REVIEW))
from audit import models, REAL, SEEDS, read_models
from measure import measure

import numpy as np
import pandas as pd

COS = "matched_conditional_cos"
FIELDS = ["F1",COS,"rival_hit","accuracy","NLL"]
PAIRS = (("Hu-H",1,0),("E-Hu",2,1),("E-H",2,0))


def baseline(ds):
    """Yield H and E with the common endpoint first, then separate validation choices."""
    if ds in ("USC","MOT","REALDISP"):
        for tag,d,z,q,_,_ in models(ds):
            if ds=="REALDISP":
                with np.load(REAL/tag/"predictions.npz") as f:
                    assert f["endpoints"][0]=="selected"
                    early = f["logits"][:,[list(f["methods"]).index(a) for a in ("H","E")],0]
            else:
                old,new = ROOT/"phase1/results"/ds,ROOT/"phase2/results"/ds
                if tag=="tree":
                    assert (pd.read_csv(old/"per_arm.csv")[["H","E"]]==30).all().all()
                early = read_models(tag,old,new,d)[0][:,1:,2]
            yield tag,d,SEEDS,2*np.log(q),2,[("30",z[:,1:]),("selected",early)]
        return
    pamap = ds=="PAMAP2"
    src = ROOT/"external"/("pamap2" if pamap else "har_published")/"results"
    if ds=="UCI_BN":
        src = OUT/"uci_bn"
    with np.load(src/"predictions.npz") as a:
        d = pd.DataFrame(dict(person=a["person"],y=a["labels"]))
        seeds = tuple(a["seeds"])
        ix = [list(a["methods"]).index(m) for m in ("H","E")]
        z = a["logits"][:,ix]
        if pamap:
            np.testing.assert_array_equal(a["endpoints"],["selected","30"])
            np.testing.assert_array_equal(seeds,SEEDS[:3])
            meta = pd.read_csv(src/"index.csv")
            np.testing.assert_array_equal(meta[d.columns],d)
            with np.load(src/"teachers.npz") as b:
                q = 2*np.log(b["reference"])
            yield "tree",meta,seeds,q,2,[("30",z[:,:,1]),("selected",z[:,:,0])]
        else:
            assert int(a["temperature"])==1 and len(d)==2947 and d.person.nunique()==9
            yield "cnn",d,seeds,a["teacher_logits"].astype(float),1,[("common",z)]


def new_student(ds,tag,d,seeds):
    if ds=="UCI_BN":
        with np.load(OUT/"uci_bn/predictions.npz") as f:
            return [f["logits"][:,list(f["methods"]).index("Hu")]],None
    if ds=="UCI":
        with np.load(ROOT/"external/har_published/results/hu.npz") as f:
            np.testing.assert_array_equal(f["seeds"],seeds)
            return [f["logits"]],None
    path = OUT/ds/tag
    inner = pd.read_csv(path/"inner.csv.gz")
    n = d.groupby("fold").person.nunique()
    assert inner.v.ne(inner.h).all() and set(inner.seed)==set(seeds)
    weights = inner.v.map(n)
    fields = ["val_nll","train_nll","val_f1","train_f1"]
    keys = [inner.h,inner.epoch]
    curve = inner[fields].mul(weights,axis=0).groupby(keys).sum().div(weights.groupby(keys).sum(),axis=0)
    locked = pd.read_csv(path/"curves.csv").set_index(["h","epoch"]).sort_index()
    np.testing.assert_allclose(curve,locked[fields],atol=1e-9)
    pick = curve.val_nll.unstack().idxmin(axis=1)
    delta = curve.xs(30,level=1)-curve.xs(20,level=1)
    late = delta.assign(epoch=pick,reversal=(delta.val_nll>0)&(delta.train_nll<0),
                        dataset=ds,teacher=tag).reset_index()
    with np.load(path/"predictions.npz") as a:
        np.testing.assert_array_equal(a["seeds"],seeds)
        np.testing.assert_array_equal(a["epochs"],pick)
        np.testing.assert_array_equal(a["endpoints"],["selected","30"])
        z = a["logits"]
        same = d.fold.map(pick).eq(30).to_numpy()
        np.testing.assert_array_equal(z[:,0,same],z[:,1,same])
        return [z[:,1],z[:,0]],late


def differences(ds,tag,d,seeds,ref,t,ep,old,hu):
    z = np.stack([old[:,0],hu,old[:,1]],axis=1).astype(float)
    assert z.shape==(len(seeds),3,len(d),d.y.nunique()) and np.isfinite(z).all()
    for person,g in d.groupby("person"):
        y = g.y.to_numpy()
        a = z[:,:,g.index]
        m = measure(a,ref[g.index],y,t)
        correct = a.argmax(-1)==y
        for contrast,i,j in PAIRS:
            fixed = (correct[:,i]&~correct[:,j]).sum(1)
            lost = (~correct[:,i]&correct[:,j]).sum(1)
            gap = {f:m[f][:,i]-m[f][:,j] for f in FIELDS}
            np.testing.assert_allclose(gap["accuracy"],100*(fixed-lost)/len(g),atol=1e-10)
            yield pd.DataFrame(dict(dataset=ds,teacher=tag,endpoint=ep,contrast=contrast,
                person=person,seed=seeds,n=len(g),fixed=fixed,lost=lost,**gap))


def summary(g):
    # A shared seed draw across all people preserves pairing within a fitted experiment.
    rng = np.random.default_rng(1357)
    n,s = g.person.nunique(),g.seed.nunique()
    people = rng.integers(n,size=(20000,n))
    weights = rng.multinomial(s,[1/s]*s,20000)/s
    per = g.groupby("person")[FIELDS].mean()
    other = g.groupby("seed")[FIELDS].mean()
    pos = per[COS]>0
    record = dict(**per.mean(),people=n,seeds=s,closer=pos.sum(),
                  down=per.F1.lt(0).sum(),closer_down=(pos&per.F1.lt(0)).sum(),
                  seeds_down=other.F1.lt(0).sum(),fixed=g.fixed.sum(),lost=g.lost.sum())
    for key in ("F1",COS):
        a = g.pivot(index="person",columns="seed",values=key).to_numpy()
        dist = (a[people].mean(1)*weights).sum(1)
        record[key+"_lo"],record[key+"_hi"] = np.quantile(dist,[.025,.975])
    return record


def score_refreshed():
    """Report the paper's pooled accuracy alongside person-balanced F1."""
    from sklearn.metrics import f1_score
    path = OUT/"uci_bn"
    with np.load(path/"predictions.npz") as a, np.load(ROOT/"external/har_published/results/predictions.npz") as b:
        for key in ("person","labels","seeds"):
            np.testing.assert_array_equal(a[key],b[key])
        np.testing.assert_array_equal(a["logits"][:,0],b["logits"][:,0])
        u,y = a["person"],a["labels"]
        tags = [(42,"teacher")]+[(s,m) for s in a["seeds"] for m in a["methods"]]
        pred = np.vstack([a["teacher_logits"].argmax(1),a["logits"].argmax(-1).reshape(-1,len(y))])
    rows = []
    for (seed,method),guess in zip(tags,pred,strict=True):
        scores = [f1_score(y[u==i],guess[u==i],average="macro") for i in np.unique(u)]
        rows.append((method,seed,100*np.mean(guess==y),100*np.mean(scores)))
    return pd.DataFrame(rows,columns=["method","seed","window_accuracy","F1"])


def main():
    rows,curves = [],[]
    for ds in ("USC","MOT","REALDISP","PAMAP2","UCI","UCI_BN"):
        for tag,d,seeds,ref,t,old in baseline(ds):
            new,late = new_student(ds,tag,d,seeds)
            if late is not None:
                curves.append(late)
            for (ep,z),hu in zip(old,new,strict=True):
                rows.extend(differences(ds,tag,d,seeds,ref,t,ep,z,hu))
    pairs = pd.concat(rows,ignore_index=True)
    keys = ["dataset","teacher","endpoint"]
    unit = keys+["person","seed"]
    parts = {k:g.set_index(unit,verify_integrity=True)[FIELDS].sort_index()
             for k,g in pairs.groupby("contrast")}
    np.testing.assert_allclose(parts["Hu-H"]+parts["E-Hu"],parts["E-H"],rtol=0,atol=1e-11)
    prev = pd.read_csv(REVIEW/"results/har_pairs.csv").query("contrast=='E-H'")
    ix = ["dataset","teacher","person","seed"]
    anchor = prev.set_index(ix)[FIELDS]
    now = parts["E-H"].xs("30",level="endpoint")
    np.testing.assert_allclose(now.loc[anchor.index],anchor,atol=1e-10,rtol=0)
    for ds,folder in [("PAMAP2","pamap2"),("UCI","har_published")]:
        stored = pd.read_csv(ROOT/"external"/folder/"results/pairs.csv").query("contrast=='E-H'")
        if "endpoint" in stored:
            stored = stored[stored.endpoint.astype(str)=="30"]
        key = ["person","seed"]
        a = stored.set_index(key).sort_index()[FIELDS]
        b = pairs[(pairs.dataset==ds)&(pairs.endpoint!="selected")&(pairs.contrast=="E-H")]
        pd.testing.assert_frame_equal(a,b.set_index(key).sort_index()[FIELDS],atol=1e-10,rtol=0)
    refreshed = score_refreshed()
    score = refreshed[refreshed.method!="teacher"].pivot(index="seed",columns="method",values="F1")
    for pair,_,_ in PAIRS:
        i,j = pair.split("-")
        delta = parts[pair].loc["UCI_BN"].groupby("seed").F1.mean()
        np.testing.assert_allclose(score[i]-score[j],delta,atol=1e-10,rtol=0)
    refreshed.to_csv(OUT/"uci_bn/scores.csv",index=False)
    keys += ["contrast"]
    table = pd.DataFrame([{**dict(zip(keys,k)),**summary(g)} for k,g in pairs.groupby(keys)])
    pairs.to_csv(OUT/"pairs.csv",index=False)
    by_person = pairs.groupby(["dataset","endpoint","person","contrast"])[FIELDS].mean()
    by_person.to_csv(OUT/"people.csv")
    by_seed = pairs.groupby(keys+["seed"])[FIELDS].mean()
    by_seed.to_csv(OUT/"seeds.csv")
    pd.concat(curves).to_csv(OUT/"late.csv",index=False)
    table.to_csv(OUT/"summary.csv",index=False)
    print(table[table.endpoint!="selected"][keys+[COS,"F1","closer","down","seeds_down",
          "fixed","lost"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
