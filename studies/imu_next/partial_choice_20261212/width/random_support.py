"""Post-hoc diagnostics for class coverage and conditional split-budget sensitivity."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from random_scores import choose,write
from random_train import meta,SEEDS,WIDTHS,METHODS,target,HERE


def class_scores(y,preds):
    out=[]
    for pred in preds:
        yes=np.bincount(y[y==pred],minlength=15)
        denom=np.bincount(y,minlength=15)+np.bincount(pred,minlength=15)
        out.append(200*yes/np.maximum(1,denom))
    return np.mean(out,axis=0)


def coverage(results):
    d=meta("dev")
    y=np.repeat(d.class_id.to_numpy(),3)
    person=np.repeat(d.person.to_numpy(),3)
    labels=d.drop_duplicates("class_id").set_index("class_id").label
    lookup=results.set_index(["split","width","view"])
    rows=[]
    support=[]
    comparisons=[]
    for seed in SEEDS:
        with np.load(target(seed)) as z:
            p,folds,flags=z["pred"],z["folds"],z["flag"]
        clean=np.repeat(np.ptp(folds[0].reshape(-1,3),axis=1)==0,3)
        known=np.zeros(len(y),bool)
        for f in range(3):
            use=folds[1]==f
            known[use]=np.isin(person[use],person[~use])
        for h,width in enumerate(WIDTHS):
            for part,mask in [("row_auto",~flags[h,:,-1]),("row_clean",clean)]:
                for c in range(15):
                    support.append(dict(split=seed,width=width,view=part,label=labels[c],
                              dev_records=(y==c).sum()//3,windows=(mask&(y==c)).sum()))
            valid=np.bincount(y[clean],minlength=15)>0
            for m,method in enumerate(METHODS):
                grouped=p[1,h,:,m]
                full=class_scores(y,grouped)
                small=class_scores(y[clean],grouped[:,clean])
                np.testing.assert_allclose(full.mean(),lookup.loc[(seed,width,"record_all"),method],atol=1e-8)
                np.testing.assert_allclose(small.mean(),lookup.loc[(seed,width,"record_subset"),method],atol=1e-8)
                if seed==SEEDS[0]:
                    a=np.mean([100*f1_score(y[clean],v[clean],average="macro",labels=np.flatnonzero(valid),
                                               zero_division=0) for v in grouped])
                    np.testing.assert_allclose(a,small[valid].mean())
                pieces=dict(denominator=small.mean()-small[valid].mean(),
                     matched_classes=small[valid].mean()-full[valid].mean(),
                     class_mix=full[valid].mean()-full.mean())
                total=small.mean()-full.mean()
                np.testing.assert_allclose(total,sum(pieces.values()),atol=1e-9)
                rows.append(dict(width=width,split=seed,method=method,classes=valid.sum(),total=total,
                               subset_all=small.mean(),subset_supported=small[valid].mean(),
                               full_supported=full[valid].mean(),full_all=full.mean(),**pieces))
                for scope,ix in (("all",clean),("known_only",clean&known)):
                    one=class_scores(y[ix],p[0,h,:,m][:,ix])
                    two=class_scores(y[ix],grouped[:,ix])
                    comparisons.append(dict(split=seed,width=width,method=method,scope=scope,
                         windows=ix.sum(),row_minus_group=one.mean()-two.mean()))
    write("random_support",rows)
    write("random_known",comparisons)
    coverage=pd.DataFrame(support)
    agg=coverage.groupby(["width","view","label","dev_records"]).windows.agg(
        absent=lambda x:(x==0).sum(),mean_windows="mean",minimum="min",maximum="max").reset_index()
    write("random_classes",agg)
    print(pd.DataFrame(rows).query("method=='native'").groupby("width").mean(numeric_only=True).round(3))


def reuse(results):
    rng=np.random.default_rng(121214)
    rows=[]
    for count in (1,5,10,20,40):
        if count==1:
            idx=np.arange(40)[:,None]
        elif count==40:
            idx=np.arange(40)[None,:]
        else:
            idx=np.array([rng.choice(40,count,replace=False) for _ in range(2000)])
        for w,frame in results.groupby("width"):
            avg={}
            for name,d in frame.groupby("view"):
                data=d.sort_values("split")
                np.testing.assert_array_equal(data.split,SEEDS)
                avg[name]=data[list(METHODS)].to_numpy()[idx].mean(axis=1)
            ref=avg["record_all"]
            for name,mat in avg.items():
                diff=mat-ref
                gap=diff[:,0]-diff[:,1]
                rows.append(dict(width=w,view=name,count=count,draws=len(mat),
                         same_group_pct=100*(choose(mat)==choose(ref)).mean(),
                         native_mae=np.abs(diff[:,0]).mean(),gap_mae=np.abs(gap).mean(),
                         **{"select_"+m:int((choose(mat)==m).sum()) for m in METHODS}))
    write("random_budget",rows)


if __name__=="__main__":
    data=pd.read_csv(HERE/"random_by_split.csv")
    coverage(data)
    reuse(data)
