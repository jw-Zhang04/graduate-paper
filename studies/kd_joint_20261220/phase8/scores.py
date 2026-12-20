"""Unseen-user decisions and macro F1 at fixed and independently selected epochs."""
import sys
import numpy as np
import pandas as pd

from mechanisms import OUT, PREV, KEY, SETS, metadata, read_pilot, competitors, decisions, changes
from evidence import baseline, measure, FIELDS, summary, select


def selection(dest,d):
    val = pd.read_csv(dest/"inner.csv.gz")
    curve,best = select(val,d.groupby("fold").person.nunique())
    epochs = best.set_index("h").epoch
    x = curve.set_index(["h","epoch"])[["train_nll","val_nll","train_f1","val_f1"]]
    late = x.xs(30,level=1)-x.xs(20,level=1)
    both = val.set_index(["h","v","seed","epoch"])[["train_nll","val_nll"]]
    diff = both.xs(30,level=3)-both.xs(20,level=3)
    bad = (diff.train_nll<0)&(diff.val_nll>0)
    late["runs"] = bad.groupby(level=0).size()
    late["single_reversed"] = bad.groupby(level=0).sum()
    late["reversed"] = (late.train_nll<0)&(late.val_nll>0)
    late["epoch"] = epochs
    return epochs,late.reset_index()


def load(path,test,seeds,arms,sel):
    # The first two datasets also keep predictions from students trained on the same people.
    fixed = np.full((len(seeds),len(arms),len(test),test.y.nunique()),np.nan)
    early = np.full_like(fixed[:,0],np.nan)
    with np.load(path/"predictions.npz") as a:
        np.testing.assert_array_equal(a["arms"],arms)
        np.testing.assert_array_equal(a["seeds"],seeds)
        np.testing.assert_array_equal(a["epochs"],sel)
        for h,rows in test.groupby("fold"):
            z = np.stack([a[f"z_{h}_{s}"] for s in seeds])
            known = z.shape[2]==len(test)
            fixed[:,:,rows.index] = z[:,:,rows.index] if known else z
            pick = arms.index("P") if "P" in arms else arms.index("Q")
            if sel[h]==30:
                early[:,rows.index] = fixed[:,pick,rows.index]
            else:
                w = np.stack([a[f"early_{h}_{s}"] for s in seeds])
                early[:,rows.index] = w[:,rows.index] if known else w
    assert np.isfinite(fixed).all() and np.isfinite(early).all()
    return fixed,early


def contrast(test,ref,seeds,z,arms,pilot,ep):
    scores,pairs = [],[]
    for u,w in test.groupby("person"):
        y = w.y.to_numpy()
        b = z[:,:,w.index]
        metrics = measure(b,ref[w.index],y,2)
        r = competitors(y,pilot[w.index])
        d = decisions(b,y,r)
        keys = dict(person=u,seed=seeds,fold=w.fold.iat[0],n=len(y),endpoint=ep)
        for j,m in enumerate(arms):
            levels = {k:metrics[k][:,j] for k in FIELDS}
            scores.append(pd.DataFrame(dict(**keys,arm=m,**levels,
                         same_r=d["matched"][:,j].sum(-1),wrong=(~d["hits"][:,j]).sum(-1),
                         wrong_r=(~d["hits"][:,j]&d["matched"][:,j]).sum(-1))))
        for a,m in [("Q",b0) for b0 in arms if b0!="Q"]+[("P","H"),("E","H")]:
            i,j = arms.index(a),arms.index(m)
            gains = {k:metrics[k][:,i]-metrics[k][:,j] for k in FIELDS}
            more = changes(d,i,j,slice(None))
            np.testing.assert_allclose(gains["accuracy"],100*more["hits"]/len(y),atol=1e-10)
            pairs.append(pd.DataFrame(dict(**keys,contrast=a+"-"+m,**gains,**more)))
    return pd.concat(scores),pd.concat(pairs)


def score(ds,pilot,tag,test,seeds,ref,t,endpoints):
    assert t==2 and np.array_equal(test.index,np.arange(len(test)))
    a,b = PREV/ds/tag,OUT/ds/tag
    epochs,late = selection(b,test)
    prev,_ = selection(a,test)
    z,p = load(a,test,seeds,["H","E","P"],prev)
    v,q = load(b,test,seeds,["Q","M"],epochs)
    src = dict(endpoints)
    np.testing.assert_allclose(z[:,:2],src["30"],atol=1e-5,rtol=0)
    np.testing.assert_array_equal(z[:,:2].argmax(-1),src["30"].argmax(-1))
    f = np.concatenate([src["30"],z[:,2:3],v],axis=1)
    g = np.concatenate([src["selected"],p[:,None],q[:,None]],axis=1)
    fixed = contrast(test,ref,seeds,f,["H","E","P","Q","M"],pilot,"30")
    sel = contrast(test,ref,seeds,g,["H","E","P","Q"],pilot,"selected")
    return [pd.concat(i,ignore_index=True) for i in zip(fixed,sel)]+[late]


def main(datasets):
    output = [[],[],[]]
    for ds in datasets:
        d = metadata(ds)
        _,pilot = read_pilot(ds,d)
        test = d[d["eval"]].reset_index(drop=True) if d["eval"].any() else d
        for args in baseline(ds):
            tag,idx = args[:2]
            pd.testing.assert_frame_equal(test[["y","fold","person"]],idx[["y","fold","person"]])
            if not (OUT/ds/tag/"predictions.npz").exists() and datasets!=SETS:
                continue
            for rows,x in zip(output,score(ds,pilot,*args),strict=True):
                rows.append(x.assign(dataset=ds,teacher=tag))
    levels,pairs,late = [pd.concat(x,ignore_index=True) for x in output]
    idcols = KEY+["person","seed","arm","endpoint"]
    orig = pd.read_csv(PREV/"scores.csv.gz",dtype={"endpoint":str}).set_index(idcols)
    check = levels[levels.arm.isin(["E","H","P"])].set_index(idcols,verify_integrity=True)
    np.testing.assert_allclose(check[FIELDS],orig.loc[check.index,FIELDS],atol=1e-9,rtol=0)
    keys = KEY+["endpoint","contrast"]
    result = []
    for key,part in pairs.groupby(keys):
        a = summary(part)
        a.update(wins=(part.groupby("person").F1.mean()>0).sum(),
                 seeds_up=(part.groupby("seed").F1.mean()>0).sum())
        for k in ["direct","gap","actual"]:
            a[k] = part[k].mean()
        for k in ["n","beat","blocked","hits"]:
            a[k] = part[k].sum()
        result.append(dict(zip(keys,key))|a)
    result = pd.DataFrame(result)
    if datasets==SETS:
        for file,x in [("scores.csv.gz",levels),("paired.csv.gz",pairs),
                       ("summary.csv",result),("late.csv",late)]:
            x.to_csv(OUT/file,index=False)
        levels.groupby(KEY+["endpoint","arm"])[FIELDS].mean().to_csv(OUT/"levels.csv")
        users = pairs.groupby(["dataset","person","endpoint","contrast"])[FIELDS].mean()
        runs = pairs.groupby(keys+["seed"])[FIELDS].mean()
        users.to_csv(OUT/"people.csv")
        runs.to_csv(OUT/"seeds.csv")
        by = ["endpoint","contrast"]
        agg = users.groupby(by).mean()
        for name,values in [("people",users),("seeds",runs),("conditions",result)]:
            agg[name] = values.groupby(by).size()
            agg[name+"_up"] = values.groupby(by).F1.agg(lambda x:(x>0).sum())
        counts = result.groupby(by)[["n","fixed","lost","beat","blocked","hits"]].sum()
        agg.join(counts).to_csv(OUT/"overall.csv")
    print(result[result.endpoint=="30"][keys+["F1","wins","seeds_up","direct","actual",
                                             "beat","blocked","hits"]].round(4).to_string(index=False))


if __name__=="__main__":
    main(tuple(sys.argv[1:]) or SETS)
