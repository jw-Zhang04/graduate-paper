"""Paired per-person inference with explicit class coverage."""
from pathlib import Path
import numpy as np
import pandas as pd

from check_plan import read, cases

ROOT = Path(__file__).resolve().parent
ARMS = ["CE","LS10","P3","P6","Fold"]
SEEDS = [9101,9102,9103,9201,9202,9203]
CASES = [case for case,_ in list(cases())[:3]]
ACTIONS = ["walk","run","sit","stand","stairs"]
KEYS = ["ds","person","h","seed","case","arm"]
METRICS = ["F1","acc","minor","false_walk","walk","corrected","broken"]
PAIRS = [(h,s) for h in range(4) for s in SEEDS]


def predictions(external,sample):
    if external:
        t = pd.read_csv(ROOT/"external_index.csv.gz").assign(ds="AR11")
        with np.load(ROOT/"external_classes.npz") as z:
            assert len(z.files)==360
            for h,seed in PAIRS:
                yield t,h,seed,{(c,a):z[f"{h}_{seed}_{c}_{a}"] for c in CASES for a in ARMS}
    else:
        e = read("evaluation")
        directory = "sampling" if sample else "runs"
        for h,seed in PAIRS:
            with np.load(ROOT/directory/f"f{h}_{seed}.npz") as z:
                ix = z["index"]
                np.testing.assert_array_equal(ix,np.flatnonzero(e.h==h))
                logits = {(c,a):z[c+"_"+a] for c in CASES for a in ARMS if not sample or (c!="WISDM80" and a in ("CE","LS10","P6"))}
                assert all(v.shape==(len(ix),5) and np.isfinite(v).all() for v in logits.values())
                yield e.iloc[ix].reset_index(drop=True),h,seed,{k:v.argmax(1) for k,v in logits.items()}


def scores(external,sample=False):
    rows,acts = [],[]
    for t,h,seed,preds in predictions(external,sample):
        y = t.action.values
        g = t.groupby(["ds","person"]).ngroup().values
        ids = t[["ds","person"]].groupby(g).first()
        n = len(ids)
        b = g*5+y
        for (c,a),p in preds.items():
            ref = preds[c,"LS10"]
            assert p.shape==y.shape and p.min()>=0 and p.max()<=4
            cm = np.bincount(5*b+p,minlength=n*25).reshape(n,5,5)
            count = cm.sum(2)
            total = count.sum(1)
            complete = (count>0).all(1)
            diag = np.diagonal(cm,axis1=1,axis2=2)
            cor = np.bincount(b,weights=(ref!=y)&(p==y),minlength=n*5).reshape(n,5)
            bad = np.bincount(b,weights=(ref==y)&(p!=y),minlength=n*5).reshape(n,5)
            np.testing.assert_array_equal(diag-cor+bad,np.bincount(b,weights=ref==y,minlength=n*5).reshape(n,5))
            assert external or complete.all()
            rates = cm*100/np.where(count[:,:,None]>0,count[:,:,None],np.nan)
            rec = np.diagonal(rates,axis1=1,axis2=2)
            f1 = (200*diag/np.maximum(count+cm.sum(1),1)).mean(1)
            d = ids.assign(h=h,seed=seed,case=c,arm=a,n=total,F1=np.where(complete,f1,np.nan),
                           acc=100*diag.sum(1)/total,minor=rec[:,1:].mean(1),
                           false_walk=rates[:,1:,0].mean(1),walk=rec[:,0],stairs=rec[:,4],
                           corrected=100*cor.sum(1)/total,broken=100*bad.sum(1)/total)
            rows.append(d)
            for i,name in enumerate(ACTIONS):
                keep = count[:,i]>0
                out = d.loc[keep,KEYS].copy()
                r = count[keep,i]
                out = out.assign(action=name,n=r,recall=rec[keep,i],fix=100*cor[keep,i]/r,damage=100*bad[keep,i]/r)
                for j,other in enumerate(ACTIONS):
                    out["to_"+other] = rates[keep,i,j]
                acts.append(out)
    return pd.concat(rows,ignore_index=True),pd.concat(acts,ignore_index=True)


def paired(d, metric, c, ext):
    table = d.pivot(index=["ds","person","h","seed"],columns=["case","arm"],values=metric)
    table = table.dropna()
    ls,q = table[c,"LS10"], table[c,"P6"]
    dlt = q-ls
    gain = table["equal","P6"]-table["equal","LS10"]
    contrasts = pd.DataFrame(dict(net=dlt,vs_CE=q-table[c,"CE"]))
    if (c,"P3") in table:
        contrasts["gyro"] = q-table[c,"P3"]
        contrasts["fine"] = q-table[c,"Fold"]
    if c!="equal":
        contrasts["base_drop"] = ls-table["equal","LS10"]
        contrasts["interaction"] = dlt-gain
        contrasts["vs_balanced"] = q-table["equal","LS10"]
    people = contrasts.groupby(level=["ds","person"]).mean()
    ds = people.groupby(level="ds").mean()
    folds = contrasts.groupby(level=["h","ds"]).mean().groupby(level="h").mean()
    seeds = contrasts.groupby(level=["seed","ds"]).mean().groupby(level="seed").mean()
    rng = np.random.default_rng(241225)
    reps = []
    for name,g in people.groupby(level="ds"):
        indices = rng.integers(0,len(g),size=(10000,len(g)))
        reps.append(g.values[indices].mean(1))
    boot = np.mean(reps,axis=0)
    assert len(people)==((18 if metric=="F1" else 32) if ext else 64 if c=="WISDM80" else 112)
    # Bottom group is redefined without the evaluated seed for each paired comparison.
    baseline = table["equal","LS10"]
    grouped = baseline.groupby(level=["ds","person","h"])
    others = (grouped.transform("sum")-baseline)/(len(SEEDS)-1)
    bottom = others.groupby(level=["ds","seed","h"] if ext else ["ds","seed"]).rank(pct=True,method="average")<=.25
    low = contrasts[bottom].groupby(level="ds").mean().mean()
    rows = []
    for j,k in enumerate(people):
        lo,hi = np.quantile(boot[:,j],[.025,.975])
        loo = [ds.drop(i)[k].mean() for i in ds.index] if not ext else [np.nan]
        rows.append(dict(case=c,metric=metric,contrast=k,mean=ds[k].mean(),lo=lo,hi=hi,
                         n=len(people),better=(people[k]>1e-10).sum(),worse=(people[k]<-1e-10).sum(),
                         median=people[k].median(),bottom=low[k],first=seeds[k].iloc[:3].mean(),
                         second=seeds[k].iloc[3:].mean(),positive_folds=(folds[k]>0).sum(),
                         positive_ds=(ds[k]>0).sum(),loo_min=min(loo),loo_max=max(loo)))
    return rows

def compare_delivery():
    # Keep the same people and seeds across the two implementations of the same shares.
    panels = []
    for prefix in ["","sample_"]:
        d = pd.read_csv(ROOT/(prefix+"people.csv.gz"))
        panels.append(d.pivot(index=["ds","person","h","seed"],columns=["case","arm"],
                              values=["F1","minor","stairs","acc"]))
    weighted,drawn = panels
    pd.testing.assert_index_equal(weighted.index,drawn.index)
    out = {}
    for label,p in zip(["weighted","drawn"],panels):
        for metric in ["F1","minor","stairs","acc"]:
            d = p[metric,"walk80","P6"]-p[metric,"walk80","LS10"]
            out[label+"_"+metric] = d
    out["balanced_LS10_sampling_gain"] = drawn["F1","equal","LS10"]-weighted["F1","equal","LS10"]
    result = pd.DataFrame(out).groupby(level=["ds","person"]).mean()
    assert len(result)==112
    result.to_csv(ROOT/"delivery.csv",float_format="%.10f")


def summarize(external,sample=False):
    assert not (external and sample)
    prefix = "external_" if external else "sample_" if sample else ""
    d,actions = scores(external,sample)
    assert not d.duplicated(KEYS).any()
    assert len(d)==(36*4 if external else 112)*6*(6 if sample else 15)
    assert not actions.duplicated(KEYS+["action"]).any()
    def save(z,filename):
        z.to_csv(ROOT/(prefix+filename),index=False,float_format="%.12g")
    save(d,"people.csv.gz")
    keys = ["ds","case","arm"]
    cols = ["recall","fix","damage",*["to_"+a for a in ACTIONS]]
    act = actions.groupby(keys+["action"])[cols].mean().reset_index()
    save(act,"actions.csv")
    dom = d.groupby(keys)[METRICS].mean().reset_index()
    save(dom,"domains.csv")
    full = dom.groupby(["case","arm"])[METRICS].mean().reset_index()
    if not external:
        minor = dom[dom.ds!="WISDM"].groupby(["case","arm"]).F1.mean().rename("other_ds")
        full = full.join(minor,on=["case","arm"])
    save(full,"summary.csv")
    print(prefix,full.round(4).to_string(index=False))
    ls = d[d.arm=="LS10"].set_index(KEYS[:-1]).acc
    np.testing.assert_allclose(d.acc-ls.reindex(pd.MultiIndex.from_frame(d[KEYS[:-1]])).values,
                               d.corrected-d.broken,rtol=0,atol=1e-10)
    rows = []
    for c in CASES:
        if sample and c=="WISDM80":
            continue
        if external:
            rows.extend(paired(d,"F1",c,True))
        elif c=="WISDM80":
            rows.extend(paired(d[d.ds!="WISDM"],"F1",c,False))
        else:
            rows.extend(paired(d,"F1" if c=="equal" else "minor",c,False))
    report = pd.DataFrame(rows)
    save(report,"contrasts.csv")
    print(report.round(4).to_string(index=False))
    save(pd.DataFrame(paired(d,"stairs","walk80",external)),"stairs.csv")
    if sample:
        audit = []
        for h,seed in PAIRS:
            with np.load(ROOT/"sampling"/f"f{h}_{seed}.npz") as z:
                audit.append(pd.DataFrame({k[6:]:z[k] for k in z.files if k.startswith("audit_")}))
        audit = pd.concat(audit,ignore_index=True)
        assert len(audit)==48 and audit.err.max()<1e-6 and audit.steps.sum()*3==419904
        save(audit,"audit.csv")
        compare_delivery()
    elif not external:
        parts = [ROOT/"runs"/f"f{h}_{seed}" for h,seed in PAIRS]
        for suffix,file in [(".csv","training.csv"),("_targets.csv","targets.csv")]:
            audit = pd.concat([pd.read_csv(str(p)+suffix) for p in parts],ignore_index=True)
            if suffix==".csv":
                assert len(audit)==360 and audit.steps.sum()==1049760
                assert audit.epochs.eq(6).all() and not audit.duplicated(["h","seed","case","arm"]).any()
            else:
                assert len(audit)==24 and audit.filter(regex="_err$").max().max()<1e-6
            save(audit,file)


if __name__=="__main__":
    import sys
    summarize("--external" in sys.argv,"--sample" in sys.argv)
