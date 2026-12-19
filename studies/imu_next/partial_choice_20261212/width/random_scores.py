"""Evaluate removal-only screens and grouped refits on identical and complete target sets."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from random_train import N,SEEDS,MODES,METHODS,WIDTHS,RULES,target,layout,meta,macro
from choose_width import best,write

ORDER=np.array([1,2,0])
METRICS=[*METHODS,"gap"]
VIEWS=["row_all","row_exact","row_auto","row_clean","record_subset","record_all"]


def choose(values):
    return np.array(METHODS)[ORDER[best(values[...,ORDER])]]


def run_one(seed,t):
    y=np.repeat(t.class_id.to_numpy(),3)
    person=np.repeat(t.person.to_numpy(),3)
    record=np.arange(3*N)//3
    with np.load(target(seed)) as z:
        for k,v in dict(modes=MODES,methods=METHODS,widths=WIDTHS,rules=RULES,split=seed,
                        folds=layout(seed),model_seeds=[seed+1000,seed+2000],record=t.record).items():
            np.testing.assert_array_equal(z[k],v)
        folds,p,fit,flags=z["folds"],z["pred"],z["train_f1"],z["flag"]
    assert p.shape==(2,3,2,3,3*N) and (p>=0).all() and (p<15).all() and np.isfinite(fit).all()
    assert flags.shape==(3,3*N,len(RULES)) and flags.dtype==bool
    clean=np.repeat(np.ptp(folds[0].reshape(-1,3),axis=1)==0,3)
    assert clean.any()
    all_rows=np.ones_like(clean)
    support=[]
    for m,fold in enumerate(folds):
        for i in range(3):
            tr=fold!=i
            te=~tr
            overlap=np.isin(record[te],record[tr])
            np.testing.assert_array_equal(overlap,~clean[te] if m==0 else np.zeros(te.sum(),bool))
            classes=np.unique(y[tr])
            assert (np.abs(fit[m,:,:,:,i]-100*len(classes)/15)<1e-7).all()
            support.append(dict(split=seed,mode=MODES[m],fold=i,windows=tr.sum(),records=len(np.unique(record[tr])),
                people=len(np.unique(person[tr])),classes=len(classes),queries=te.sum(),overlap=overlap.sum(),
                without_training_person=(~np.isin(person[te],person[tr])).sum(),
                without_training_class=(~np.isin(y[te],classes)).sum(),mean_train_f1=fit[m,:,:,:,i].mean()))
    results=[]
    for h,width in enumerate(WIDTHS):
        exact=flags[h,:,RULES.index("exact")]
        auto=flags[h,:,RULES.index("exact_or_bidir")]
        assert np.all(~exact|auto) and np.array_equal(exact,(~clean)&(width==257))
        masks=[all_rows,~exact,~auto,clean,clean,all_rows]
        for i,keep in enumerate(masks):
            m=int(i>=4)
            pred=p[m,h][...,keep]
            s=macro(y[keep],pred)
            if seed in [SEEDS[0],SEEDS[-1]]:
                for j,k in np.ndindex(s.shape):
                    ref=100*f1_score(y[keep],pred[j,k],labels=np.arange(15),average="macro",zero_division=0)
                    np.testing.assert_allclose(s[j,k],ref,atol=1e-9)
            avg=s.mean(axis=0)
            a,b=choose(s)
            results.append(dict(split=seed,width=width,view=VIEWS[i],kept=keep.sum(),records=len(np.unique(record[keep])),
                people=len(np.unique(person[keep])),classes=len(np.unique(y[keep])),
                residual_seen=int((keep&~clean).sum()) if m==0 else 0,
                clean_lost=int((~keep&clean).sum()) if m==0 else 0,
                choice=choose(avg),forest1=a,forest2=b,agree=int(a==b),gap=avg[0]-avg[1],
                **dict(zip(METHODS,avg))))
    return support,results


def aggregate(seeds):
    dev=meta("dev")
    support,rows=[],[]
    for seed in seeds:
        a,b=run_one(seed,dev)
        support.extend(a)
        rows.extend(b)
    frame=pd.DataFrame(rows)
    k=["split","width"]
    for name,tag in (("record_all","group"),("row_clean","clean")):
        sub=frame.loc[frame.view==name,k+["choice",*METRICS]].set_index(k)
        frame=frame.join(sub.add_suffix("_"+tag),on=k,validate="many_to_one")
        frame["same_"+tag]=frame.choice==frame["choice_"+tag]
    for col in METRICS:
        frame["delta_"+col]=frame[col]-frame[col+"_group"]
    summary=[]
    for (w,v),f in frame.groupby(["width","view"],sort=False):
        assert len(f)==len(seeds)
        fields=["kept","records","people","classes","residual_seen","clean_lost",*METRICS]
        summary.append(dict(width=w,view=v,replicates=len(f),same_group=f.same_group.sum(),
                            same_clean=f.same_clean.sum(),agree=f.agree.sum(),full_classes=f.classes.eq(15).sum(),
                            **{"pick_"+s:int(f.choice.eq(s).sum()) for s in METHODS},
                            **{c:f[c].mean() for c in fields},
                            **{c+"_min":f[c].min() for c in fields},
                            **{c+"_max":f[c].max() for c in fields},
                            **{"bias_"+c:f["delta_"+c].mean() for c in METRICS},
                            **{"mae_"+c:f["delta_"+c].abs().mean() for c in METRICS}))
    paired=[]
    for width,f in frame.groupby("width"):
        for metric in METRICS:
            data=f.pivot(index="split",columns="view",values=metric)
            total=data.row_auto-data.record_all
            pieces=[data.row_auto-data.row_clean,data.row_clean-data.record_subset,data.record_subset-data.record_all]
            np.testing.assert_allclose(total,sum(pieces),atol=1e-10)
            for term,values in zip(("screen","training","subset","total","raw","exact"),
                                   [*pieces,total,data.row_all-data.record_all,data.row_exact-data.record_all]):
                paired.append(dict(width=width,metric=metric,term=term,mean=values.mean(),mae=values.abs().mean(),
                    minimum=values.min(),maximum=values.max(),positive=(values>1e-9).sum(),negative=(values< -1e-9).sum()))
    return pd.DataFrame(support),frame,pd.DataFrame(summary),pd.DataFrame(paired)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        fit,record,summary,delta=aggregate(SEEDS)
        for name,t in (("training",fit),("by_split",record),("summary",summary),("components",delta)):
            write("random_"+name,t)
        print(summary[["width","view","kept","classes","native","gap","same_group","agree"]].round(3).to_string(index=False))
