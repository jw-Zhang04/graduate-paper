"""Paired reporting on locked predictions. No fitting or hyperparameter selection."""
from itertools import combinations
import numpy as np
import pandas as pd

ID = ["ds", "fold", "person", "seed"]
ORDER = ("AICOS", "KU", "MOT", "WISDM")
PCT = ("F1", "acc", "top2")
RAW = (*PCT, "NLL", "Brier", "ECE10")
CAL = ("NLL_T", "Brier_T", "ECE10_T")
EPS = 1e-9


def ensure(test, message):
    if not test:
        raise ValueError(message)


def macro(cm):
    den = cm.sum(axis=0) + cm.sum(axis=1)
    return float(np.divide(200. * cm.diagonal(), den, out=np.zeros_like(den, dtype=float), where=den > 0).mean())


def scores(y, logits):
    """Person metrics. Labels and argmax order native; historical top2 includes boundary ties."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    ensure(z.ndim == 2 and len(y) == len(z) and np.isfinite(z).all() and len(z)>0, "unexpected logits")
    k = z.shape[1]
    ensure(y.min() >= 0 and y.max() < k, "out-of-range truth")
    # Shift before exp; NLL uses logsumexp on shifted logits (no clipping/floor).
    z = z - np.max(z, axis=1, keepdims=True)
    ex = np.exp(z)
    sm = ex.sum(axis=1)
    p = ex / sm[:, None]
    ii = np.arange(len(y))
    pred = np.argmax(z, axis=1)
    hit = pred == y
    cm = np.bincount(k*y + pred, minlength=k*k).reshape(k,k)
    conf = p[ii, pred]
    bi = np.minimum(9, (10*conf).astype(int))
    binerr = np.bincount(bi, weights=hit.astype(float) - conf, minlength=10)
    out = dict(F1=macro(cm), acc=100*hit.mean(),
               top2=100.*((z > z[ii, y, None]).sum(axis=1) < 2).mean(),
               NLL=(np.log(sm) - z[ii,y]).mean(),
               Brier=(np.square(p).sum(axis=1) - 2.*p[ii,y]+1.).mean(),
               ECE10=np.abs(binerr).sum()/len(y))
    return out, cm


def comparisons(arms, stage):
    """RotMean is formed by averaging scores of distinct trained arms, not their probabilities."""
    a = set(arms)
    lab = "LS" if "LS" in a else "LS10"
    specs = {}
    def add(name, terms):
        if set(terms) <= a:
            specs[name] = terms
    def pair(u, v):
        if u != v:
            add(u+"-"+v, {u:1., v:-1.})
    for x in sorted(a - {"CE"}):
        pair(x, "CE")
    for u, v in [("Prior6",lab),("SFixed6",lab),("Prior6","RotMean"),("SFixed6","Prior6"),
                  ("SFixed3","Prior3"),("Prior6","Prior3"),("SFixed6","SFixed3"),("Mass",lab)]:
        pair(u, v)
    add("Delta_gyro", {"SFixed6":1.,"Prior6":-1.,"SFixed3":-1.,"Prior3":1.})
    for method in ("Prior6","SFixed6"):
        for ref in ("Mass","KD","LowKD","DIST","DKD","KD3","KD6","DKD3","DKD6","DIST3","DIST6"):
            pair(method,ref)
    if stage == "performance":
        # Additional pairs go in the same descriptive (not simultaneous) table. Keep primary signs.
        for u,v in combinations(sorted(a),2):
            if v+"-"+u not in specs:
                pair(u,v)
    return specs


def with_rotmean(frame, by, cols):
    rot = frame[frame.arm.str.fullmatch(r"Rot[1-9][0-9]*")]
    if rot.empty:
        return frame
    means = rot.groupby(by,as_index=False,sort=True)[cols].mean()
    means["arm"] = "RotMean"
    return pd.concat([frame,means], ignore_index=True)


def boot_weights(names, nboot):
    weights = {}
    for ds, ids in names.items():
        n = len(ids)
        rng = np.random.default_rng([20261229, 5, ORDER.index(ds)])
        weights[ds] = rng.multinomial(n, np.repeat(1./n,n), size=nboot).astype(float)/n
    return weights


def report(people, cms, dst, stage, nboot):
    metrics = [m for m in (*RAW, *CAL) if m in people]
    keys = ["width","budget"]
    labs = sorted(people.ds.unique())
    windows = people.groupby(["ds","person"]).windows.first()
    # Fold manifest and equal window count/order were verified before entering report.
    ensure(people.groupby(["ds","person"]).fold.nunique().max()==1, "subject in two outer folds")
    ensure(people.groupby(["ds","person"]).windows.nunique().max()==1, "window denominator mismatch")
    ensure(not people.duplicated(keys+["arm",*ID]).any(), "duplicate person/seed score")
    people.to_csv(dst/"scores_person_seed.csv.gz", index=False, float_format="%.12g")
    personal, levels, seeds, pairs, split_seeds, leavepeople, leavelibs, pooled, poolpairs, rot_ranges = ([] for i in range(10))
    names = {ds: np.sort(people.loc[people.ds.eq(ds),"person"].unique()) for ds in labs}
    wt=boot_weights(names,nboot)
    for (width,budget), block in people.groupby(keys,sort=True):
        tag = dict(width=width,budget=budget)
        block=with_rotmean(block, ID, metrics+["windows"])
        # One person = one unit; no weighted pooling over people, folds or seeds.
        for arm, grp in block.groupby("arm"):
            pp=grp.groupby(["ds","fold","person"],as_index=False,sort=True)[metrics].mean()
            pp["width"],pp["budget"],pp["arm"]=width,budget,arm
            pp["windows"]=[windows.loc[(d,p)] for d,p in zip(pp.ds,pp.person)]
            pp["seed_n"]=grp.seed.nunique()
            if "CE" in set(block.arm):
                ref = block[block.arm=="CE"].groupby(["ds","person"]).F1.mean()
                delta=pp.F1.to_numpy()-np.array([ref.loc[key] for key in zip(pp.ds,pp.person)])
                pp["below_CE"]=delta < -EPS
                pp["downside_F1_pp"]=np.where(pp.below_CE,-delta,0.)
            personal.append(pp)
            valuecols=metrics+(["downside_F1_pp"] if "below_CE" in pp else [])
            by=pp.groupby("ds")[valuecols].mean()
            for ds, row in by.iterrows():
                p=pp[pp.ds==ds]
                levels.append(dict(**tag,arm=arm,ds=ds,people=len(p),windows=int(p.windows.sum()),seed_n=grp.seed.nunique(),
                           below_CE_count=int(p.below_CE.sum()) if "below_CE" in p else None,**row.to_dict()))
            if set(by.index)==set(labs):
                levels.append(dict(**tag,arm=arm,ds="All",people=len(pp),windows=int(pp.windows.sum()),seed_n=grp.seed.nunique(),
                           below_CE_count=int(pp.below_CE.sum()) if "below_CE" in pp else None,**by.mean().to_dict()))
            bs=grp.groupby(["ds","seed"])[metrics].mean().reset_index()
            for rec in bs.to_dict("records"):
                seeds.append(dict(**tag,arm=arm,**rec))
            if set(by.index)==set(labs):
                for rec in bs.groupby("seed",as_index=False)[metrics].mean().to_dict("records"):
                    seeds.append(dict(**tag,ds="All",arm=arm,**rec))
        # Summed native confusion across all windows/folds, separately per seed/library.
        cmrows = []
        for (w,b,ds,seed,arm),m in cms.items():
            if (w,b)==(width,budget):
                cmrows.append(dict(ds=ds,seed=seed,arm=arm,pooled_F1=macro(m)))
        pc=with_rotmean(pd.DataFrame(cmrows),["ds","seed"],["pooled_F1"])
        pdf={}
        for arm,g in pc.groupby("arm"):
            pdf[arm]=g.set_index(["ds","seed"]).pooled_F1.sort_index()
            for rec in g.to_dict("records"):
                pooled.append(dict(**tag,**rec))
            if set(g.ds)==set(labs):
                for rec in g.groupby("seed",as_index=False).pooled_F1.mean().to_dict("records"):
                    pooled.append(dict(**tag,arm=arm,ds="All",**rec))
        raw={a:g.set_index(ID)[metrics].sort_index() for a,g in block.groupby("arm")
             if not a.startswith("Rot") or a=="RotMean"}
        specs=comparisons(raw, stage)
        # Each rotation is additionally reported within each library, even when K differs.
        library_rotation_sets={}
        for ds in labs:
            rot=pc[pc.ds.eq(ds) & pc.arm.str.fullmatch(r"Rot[1-9][0-9]*")]
            if rot.empty:continue
            group=block[block.ds.eq(ds)]
            base=group[group.arm.eq("Prior6")][metrics].mean()
            val={arm:base-group[group.arm.eq(arm)][metrics].mean() for arm in sorted(rot.arm.unique())}
            per=pd.DataFrame(val).T
            library_rotation_sets[ds]=per
            for name,row in list(per.iterrows())+[("RotMean",per.mean()),("min_delta",per.min()),("max_delta",per.max())]:
                rot_ranges.append(dict(**tag,ds=ds,prior6_minus=name,shifts=len(val),**row.to_dict()))
        if set(library_rotation_sets)==set(labs):
            # Native K differs across datasets: summarize the product of all available offsets.
            # The independent minima/maxima bound the full equal-library Cartesian-product set;
            # they do not define fitted arms, do not select a winning configuration, and are metric-specific.
            for key in ("mean","min","max"):
                v=pd.DataFrame([getattr(m,key)() for m in library_rotation_sets.values()]).mean()
                rot_ranges.append(dict(**tag,ds="All",prior6_minus="RotMean" if key=="mean" else key+"_native_offset_product",
                                       shifts=int(np.prod([len(m) for m in library_rotation_sets.values()])),**v.to_dict()))
        for name,coeff in specs.items():
            ensure(all(raw[a].index.equals(raw[next(iter(coeff))].index) for a in coeff),
                   "paired arm coverage mismatch: "+name)
            x=sum(c*raw[a] for a,c in coeff.items())
            px=sum(c*pdf[a] for a,c in coeff.items()).groupby("ds").mean()
            for ds,v in px.items():poolpairs.append(dict(**tag,contrast=name,ds=ds,pooled_F1_delta=v))
            poolpairs.append(dict(**tag,contrast=name,ds="All",pooled_F1_delta=px.mean()))
            pers=x.groupby(["ds","person"],sort=True).mean()
            lib=pers.groupby("ds").mean()
            overall=lib.mean()
            boots=[]
            su=x.groupby(["ds","seed"]).mean()
            for (ds,seed),row in su.iterrows():
                split_seeds.append(dict(**tag,contrast=name,ds=ds,seed=seed,**row.to_dict()))
            for seed,row in su.groupby("seed").mean().iterrows():
                split_seeds.append(dict(**tag,contrast=name,ds="All",seed=seed,**row.to_dict()))
            for ds, g in pers.groupby(level="ds"):
                local=g.droplevel("ds").reindex(names[ds])
                ensure(local.notna().all().all(),"missing person arm")
                values=local.to_numpy()
                bdraw=wt[ds] @ values
                boots.append(bdraw)
                lo,hi=np.quantile(bdraw,[.025,.975],axis=0)
                for j,m in enumerate(metrics):
                    pairs.append(dict(**tag,ds=ds,contrast=name,metric=m,mean=lib.loc[ds,m],lo=lo[j],hi=hi[j],people=len(local),
                              positive=(values[:,j]>EPS).sum(),negative=(values[:,j]<-EPS).sum()))
                # Delete each person within its own library, preserving equal library weight.
                for person,row in local.iterrows():
                    loo = overall + (lib.loc[ds]-row)/((len(local)-1)*len(labs))
                    leavepeople.append(dict(**tag,contrast=name,omitted_ds=ds,omitted_person=person,**loo.to_dict()))
                if len(labs)>1:
                    ll=(len(labs)*overall-lib.loc[ds])/(len(labs)-1)
                    leavelibs.append(dict(**tag,contrast=name,omit=ds,**ll.to_dict()))
            lo,hi=np.quantile(np.mean(boots,axis=0),[.025,.975],axis=0)
            for j,m in enumerate(metrics):
                pairs.append(dict(**tag,ds="All",contrast=name,metric=m,mean=overall[m],lo=lo[j],hi=hi[j],people=len(pers),
                              positive=(pers[m]>EPS).sum(),negative=(pers[m]<-EPS).sum()))
    pd.concat(personal,ignore_index=True).to_csv(dst/"scores_person.csv.gz",index=False,float_format="%.12g")
    for path,rows in [
        ("levels.csv",levels),("levels_by_seed.csv",seeds),("contrasts.csv",pairs),
        ("contrast_by_seed.csv",split_seeds),("omit_one_person.csv.gz",leavepeople),("omit_one_library.csv",leavelibs),
        ("pooled_confusion_F1_by_seed.csv",pooled),("pooled_confusion_F1_contrasts.csv",poolpairs),
        ("rotations.csv",rot_ranges)]:
        if rows:pd.DataFrame(rows).to_csv(dst/path,index=False,float_format="%.12g")
    np.savez_compressed(dst/"pooled_confusion_counts.npz",
        **{"_".join(map(str,key)):m for key,m in sorted(cms.items())})
