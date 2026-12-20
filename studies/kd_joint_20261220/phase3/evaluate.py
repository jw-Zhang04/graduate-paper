"""Score once both teachers and all student selections are frozen."""
import numpy as np
import pandas as pd
from learn import OUT, KD, SEEDS, FIELDS, select
from train import by_person
from analyze import metrics, METRICS
from mechanism import decisions

METHODS = (*KD,"CE","LS")
ENDS = ("selected","30")
PAIRS = ("E-D","E-SU","H-Rb","H-D","E-H","Rb-D","E-Rb",
         "E-CE","E-LS","D-CE","D-LS","H-CE","H-LS")


def predictions(path,d):
    methods = METHODS if path.name=="tree" else KD
    choices = pd.read_csv(path/"selection.csv")
    with np.load(path/"predictions.npz") as f:
        np.testing.assert_array_equal(f["seeds"],SEEDS)
        np.testing.assert_array_equal(f["methods"],methods)
        np.testing.assert_array_equal(f["endpoints"],ENDS)
        z = f["logits"]
        assert z.shape==(6,len(methods),2,len(d),33) and np.isfinite(z).all()
        for h,rows in d.groupby("fold"):
            y = d.loc[d.fold!=h,["person","y"]].to_numpy()
            for seed in SEEDS:
                order = f[f"su_{h}_{seed}"]
                ids = np.arange(len(y))
                np.testing.assert_array_equal(np.sort(order),ids)
                assert (order!=ids).all() and (y==y[order]).all()
            for method in choices[(choices.h==h)&(choices.epoch==30)].method:
                saved = z[:,methods.index(method)]
                np.testing.assert_array_equal(saved[:,0][:,rows.index],saved[:,1][:,rows.index])
    return z


def validation_groups(val,best):
    selected = val.merge(best[["h","arm","method"]],on=["h","arm"])
    cells = selected.set_index(["method","v","h","seed","epoch"])[FIELDS]
    change = cells.xs(30,level="epoch")-cells.xs(20,level="epoch")
    change["diverged"] = (change.train_nll<0)&(change.val_nll>0)
    groups = change.groupby(["method","v"])
    return groups[FIELDS].mean().join(groups.diverged.agg(["sum","size"]))


def learning(path,d):
    counts = d.groupby("fold").person.nunique()
    val = pd.read_csv(path/"inner.csv.gz")
    curve,best = select(val,counts)
    pd.testing.assert_frame_equal(best,pd.read_csv(path/"selection.csv"),atol=1e-10,rtol=1e-10)
    validation_groups(val,best).to_csv(path/"validation_groups.csv")
    # Keep the selected LS strength fixed when comparing epochs 20 and 30.
    chosen = best[["h","arm"]]
    t = curve.merge(chosen,on=["h","arm"]).set_index(["method","h","epoch"])[FIELDS]
    last = t.xs(30,level="epoch")
    diff = last-t.xs(20,level="epoch")
    diff["diverged"] = (diff.train_nll<0)&(diff.val_nll>0)
    diff.to_csv(path/"late.csv")
    grouped = diff.groupby("method")
    out = grouped[FIELDS].mean().add_prefix("delta_")
    out["diverged"] = grouped.diverged.sum()
    out["earlier"] = best.assign(early=best.epoch.lt(30)).groupby("method").early.sum()
    return out.join(last.groupby("method").mean().add_prefix("at30_")).reset_index().assign(teacher=path.name)


def f1_changes(z,y):
    """Allocate the exact macro F1 difference to switches using 2 TP = F1 * denominator."""
    k = z.shape[-1]
    guesses = z.argmax(-1)
    pred,truth = np.eye(k)[guesses],np.eye(k)[y]
    den = pred.sum(-2)+truth.sum(0)
    f1 = 2*(pred*truth).sum(-2)/np.maximum(1,den)
    mid = den.mean(1)
    value = (2*truth-f1.mean(1)[:,None,:])/np.where(mid>0,mid,1)[:,None,:]
    points = (100/k)*((pred[:,1]-pred[:,0])*value).sum(-1)
    a,b = guesses[:,0],guesses[:,1]
    masks = {"unchanged":a==b,"fixed":(a!=y)&(b==y),"lost":(a==y)&(b!=y),
             "other_error":(a!=b)&(a!=y)&(b!=y)}
    return pd.DataFrame([dict(seed=s,change=key,n=mask.sum(),sum_f1=points[i,mask].sum())
                         for key,m in masks.items() for i,(s,mask) in enumerate(zip(SEEDS,m))])


def score(tag,d,z,q):
    assert np.isfinite(q).all() and (q>0).all()
    np.testing.assert_allclose(q.sum(1),1,atol=1e-12)
    keys = pd.MultiIndex.from_product([SEEDS,METHODS,ENDS],names=["seed","method","endpoint"])
    scores,moves,refs = [],[],[]
    for person,g in d.groupby("person"):
        ix,y,h = g.index,g.y.to_numpy(),g.fold.iat[0]
        info = dict(teacher=tag,person=person,h=h)
        part = z[...,ix,:].astype(float)
        vals = metrics(part,q[ix],y)
        frame = pd.DataFrame({k:v.ravel() for k,v in zip(METRICS,vals)},index=keys)
        scores.append(frame.reset_index().assign(**info))
        f1,nll = by_person(2*np.log(q[ix]),y,g.person.to_numpy())
        refs.append(dict(**info,f1=f1,nll=nll,n=len(g),classes=g.y.nunique()))
        for base in ("D","H"):
            pair = [METHODS.index(base),METHODS.index("E")]
            logits = part[:,:,1][:,pair]
            move = decisions(logits,q[ix],y,vals[2][:,:,1][:,pair])
            move = move.merge(f1_changes(logits,y),on=["seed","change","n"],validate="1:1")
            assert len(move)==4*len(SEEDS)
            np.testing.assert_allclose(move.groupby("seed").sum_f1.sum(),
                                       vals[0][:,pair[1],1]-vals[0][:,pair[0],1],atol=1e-12)
            moves.append(move.rename(columns={"sum_h_margin":"sum_base_margin"}).assign(
                **info,contrast="E-"+base))
    return pd.concat(scores),pd.concat(moves),pd.DataFrame(refs)


def effects(scores):
    n = scores.person.nunique()
    weights = np.random.default_rng(20261220).multinomial(n,np.ones(n)/n,20000)/n
    rows,people = [],[]
    for (tag,ep),g in scores.groupby(["teacher","endpoint"]):
        models = g.set_index(["method","person","h","seed"])[METRICS].sort_index()
        for name in PAIRS:
            a,b = name.split("-")
            diff = models.loc[a]-models.loc[b]
            assert len(diff)==n*len(SEEDS) and np.isfinite(diff).all().all()
            per = diff.groupby("person").mean()
            seeds,folds = (diff.groupby(k).mean() for k in ["seed","h"])
            info = dict(teacher=tag,endpoint=ep,contrast=name)
            people.append(per.reset_index().assign(**info))
            low,high = np.quantile(weights@per[["f1","cos"]].to_numpy(),[.025,.975],axis=0)
            up,down,closer = per.f1>1e-9,per.f1< -1e-9,per.cos>0
            rows.append(dict(**info,**per.mean().to_dict(),f1_low=low[0],f1_high=high[0],
                             cos_low=low[1],cos_high=high[1],up=up.sum(),down=down.sum(),
                             tie=n-up.sum()-down.sum(),closer=closer.sum(),
                             closer_down=(closer&down).sum(),mse_lower=(per.mse<0).sum(),
                             seeds_up=(seeds.f1>0).sum(),seeds_closer=(seeds.cos>0).sum(),
                             folds_up=(folds.f1>0).sum(),folds_closer=(folds.cos>0).sum(),
                             **{f"s{i}":v for i,v in seeds.f1.items()}))
    table = pd.DataFrame(rows)
    t = table.set_index(["contrast","teacher","endpoint"])[METRICS].sort_index()
    for early,late in [("H-D","E-H"),("Rb-D","E-Rb")]:
        np.testing.assert_allclose(t.loc[early]+t.loc[late],t.loc["E-D"],atol=1e-12)
    pd.concat(people).to_csv(OUT/"people.csv",index=False)
    return table


def summarize(moves,table,n):
    keys = ["teacher","contrast"]
    buckets = moves.groupby(keys+["change"])
    parts = buckets[["rate","sum_cos","sum_truth_cos","sum_other_cos","sum_f1"]].mean()
    totals = buckets[["n","teacher_correct","e_matches_teacher"]].sum()
    assert totals.n.groupby(keys).sum().eq(n*len(SEEDS)).all()
    observed = parts.groupby(keys).sum()[["sum_cos","sum_f1"]]
    base = table[table.endpoint=="30"].set_index(keys)
    np.testing.assert_allclose(observed,base.loc[observed.index,["cos","f1"]],atol=1e-12)
    for col in ("p_true","p_rival","base_margin","e_margin"):
        totals[col] = buckets["sum_"+col].sum()/totals.n
    parts.join(totals).to_csv(OUT/"changes.csv")


def main():
    d = pd.read_csv(OUT/"index.csv")
    assert d.groupby("person").fold.nunique().eq(1).all()
    paths = [OUT/"tree",OUT/"deep"]
    curves = pd.concat([learning(path,d) for path in paths])
    first,second = (predictions(path,d) for path in paths)
    outputs = []
    for path,z in zip(paths,[first,np.concatenate([second,first[:,len(KD):]],axis=1)]):
        with np.load(path/"teachers.npz") as f:
            outputs.append(score(path.name,d,z,f["reference"]))
    scores,moves,refs = (pd.concat(parts,ignore_index=True) for parts in zip(*outputs))
    assert np.isfinite(scores[METRICS]).all().all()
    levels = scores.groupby(["teacher","method","endpoint"])[METRICS].mean()
    table = effects(scores)
    summarize(moves,table,len(d))
    curves.to_csv(OUT/"learning.csv",index=False)
    scores.to_csv(OUT/"scores.csv.gz",index=False)
    moves.to_csv(OUT/"decisions.csv.gz",index=False)
    refs.to_csv(OUT/"references.csv",index=False)
    levels.to_csv(OUT/"levels.csv")
    table.to_csv(OUT/"effects.csv",index=False)
    print(levels.round(5).to_string())
    print(table.query("endpoint=='30' and contrast in ['E-D','E-H','H-Rb','E-SU']").iloc[:,:20].round(5).to_string(index=False))


if __name__=="__main__":
    main()
