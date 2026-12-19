"""Factorial training sources on the existing mixed-support users, no model selection."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from sources import CELLS, HISTORY, eligible
from train import NEW, MATCHED, K, HERE, tests, meta
from evaluate import PARTS, macro, write

METRICS=("accuracy","prior_choice","prior_probability","true_probability","wrong_into_prior","wrong_outside_prior")
FIELDS=("cell00","cell01","cell10","cell11","audio_with_donor","audio_with_own","audio",
        "motion_location","history","interaction")
METHODS=(*MATCHED,"native_minus_g")


def quantities(v):
    # v[..., method, cell]
    x=np.concatenate([v,v[...,1:2,:]-v[...,:1,:]],axis=-2)
    a,b,c,d=np.moveaxis(x,-1,0)
    s=(b-a+d-c)/2
    m=(c-a+d-b)/2
    np.testing.assert_allclose(s+m,d-a,atol=1e-9)
    return np.stack([a,b,c,d,b-a,d-c,s,m,d-a,d-c-b+a],axis=-1)


def load(dev,test):
    shape=(len(NEW),2,len(CELLS),len(test),3)
    pred=np.full(shape,-1,np.int8)
    mass=np.full(shape,np.nan)
    truth=np.full(shape,np.nan)
    called=np.zeros(shape,bool)
    y=test.class_id.to_numpy()
    for pid,idx in test.groupby("person").indices.items():
        pth=f"person_{pid:02}.npz"
        existing=dev.loc[dev.person==pid,"class_id"].unique()
        assert np.array_equal(np.isin(y[idx],existing),test.status.to_numpy()[idx]=="seen")
        with np.load(HERE/"history"/pth) as a, np.load(HISTORY/pth) as b:
            for key in ("seeds","record","branches","without","with_person"):
                np.testing.assert_array_equal(a[key],b[key])
            for key,ref in (("seeds",NEW),("branches",MATCHED),("record",test.record.to_numpy()[idx])):
                np.testing.assert_array_equal(a[key],ref)
            np.testing.assert_array_equal(b["cells"],CELLS[1:3])
            for name,out in (("pred",pred),("history_probability",mass),("truth_probability",truth)):
                x=np.concatenate([a[name][:,:,:1],b[name],a[name][:,:,1:]],axis=2)
                out[:,:,:,idx,:]=x
            called[:,:,:,idx,:]=np.isin(pred[:,:,:,idx,:],existing)
    assert pred.min()>=0 and pred.max()<K and np.isfinite(mass).all() and np.isfinite(truth).all()
    right=pred==y[:,None]
    into=(~right)&called
    outside=(~right)&~called
    assert np.all(right.astype(int)+into+outside==1)
    full=[100*right,100*called,mass,truth,100*into,100*outside]
    values={k:v.mean(axis=-1) for k,v in zip(METRICS,full)}
    return pred,values


def mean_pairs(v,table,keep,ids):
    rows=[]
    for pid in ids:
        mask=keep & (table.person.to_numpy()==pid)
        assert mask.any()
        rows.append(v[...,mask].mean(axis=-1))
    return np.stack(rows)


def estimate(table,ids,values):
    w=np.random.default_rng(121207).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=2000)/len(ids)
    rows,points,seeds=[],[],[]
    primary=[]
    for subset in PARTS:
        keep=table.status.to_numpy()==subset
        for metric,scores in values.items():
            terms=quantities(mean_pairs(scores,table,keep,ids))
            subject=terms.mean(axis=1)
            by_seed=terms.mean(axis=0)
            q=subject.mean(axis=0)
            b=(w@subject.reshape(len(ids),-1)).reshape(len(w),*q.shape)
            lo,hi=np.quantile(b,[.025,.975],axis=0)
            for m,method in enumerate(METHODS):
                base=dict(subset=subset,metric=metric,method=method)
                for h,name in enumerate(FIELDS):
                    is_primary=(metric=="accuracy" and method in ("common_g","native_minus_g") and name=="audio")
                    if is_primary:
                        primary.append(b[:,m,h]-q[m,h])
                    rows.append(dict(**base,term=name,primary=int(is_primary),mean=q[m,h],p025=lo[m,h],p975=hi[m,h],
                                     people=len(ids),positive_people=(subject[:,m,h]>1e-9).sum(),
                                     negative_people=(subject[:,m,h]<-1e-9).sum(),
                                     positive_seeds=(by_seed[:,m,h]>1e-9).sum(),
                                     negative_seeds=(by_seed[:,m,h]<-1e-9).sum()))
                for j,pid in enumerate(ids):
                    points.append(dict(**base,person=pid,**dict(zip(FIELDS,subject[j,m]))))
                for k,seed in enumerate(NEW):
                    seeds.append(dict(**base,seed=seed,**dict(zip(FIELDS,by_seed[k,m]))))
    assert len(primary)==4
    radius=np.quantile(np.abs(np.stack(primary)).max(axis=0),.95)
    for row in rows:
        if row["primary"]:
            row.update(simultaneous_low=row["mean"]-radius,simultaneous_high=row["mean"]+radius)
    main=pd.DataFrame(rows)
    prior=pd.read_csv(HERE/"matched_effects.csv").query("sample=='both' and contrast!='seen_minus_new'")
    review=main[main.term=="history"].merge(prior,left_on=["method","metric","subset"],
                                            right_on=["method","metric","contrast"],validate="1:1")
    assert len(review)==24
    np.testing.assert_allclose(review["mean"],review.point,rtol=0,atol=1e-7)
    write(rows,"source_effects")
    write(points,"source_people")
    write(seeds,"source_seeds")
    print("Simultaneous range for four primary estimates")
    print(main[main.primary==1][["subset","method","mean","simultaneous_low","simultaneous_high"]].round(4))


def sensitivity(table,pred,values):
    truth=table.class_id.to_numpy()
    both=set.intersection(*(set(truth[table.status==key]) for key in PARTS))
    cls,results,pooled=[],[],[]
    for key in ("all",*PARTS):
        take=(table.status.to_numpy()==key) if key!="all" else np.ones(len(table),bool)
        y=np.repeat(truth[take],3)
        p=pred[:,:,:,take,:].reshape(*pred.shape[:3],-1)
        f=quantities(macro(y,p))
        for j,method in enumerate(METHODS):
            pooled.append(dict(subset=key,method=method,records=take.sum(),classes=len(np.unique(y)),
                               **dict(zip(FIELDS,f[:,j].mean(axis=0)))))
        if key=="all":
            continue
        for metric,x in values.items():
            equal_class,equal_pairs=[],[]
            for y0 in sorted(set(truth[take])):
                sub=take & (truth==y0)
                ids=np.unique(table.person.to_numpy()[sub])
                paired=mean_pairs(x,table,sub,ids)
                c=quantities(paired.mean(axis=(0,1)))
                if y0 in both:
                    equal_class.append(c)
                equal_pairs.extend(quantities(paired.mean(axis=1)))
                for j,method in enumerate(METHODS):
                    cls.append(dict(subset=key,method=method,metric=metric,class_id=y0,
                                    label=table.loc[sub,"label"].iloc[0],both=int(y0 in both),
                                    people=len(ids),records=sub.sum(),**dict(zip(FIELDS,c[j]))))
            for view,data in (("common_classes",equal_class),("equal_person_class",equal_pairs)):
                for j,method in enumerate(METHODS):
                    m=np.array(data)[:,j]
                    results.append(dict(subset=key,method=method,metric=metric,units=view,n=len(data),
                                        **dict(zip(FIELDS,m.mean(axis=0)))))
    write(cls,"source_classes")
    write(pooled,"source_f1")
    write(results,"source_weighting")


if __name__=="__main__":
    t=tests()
    ids=eligible(t)
    sample=t[t.person.isin(ids)].reset_index(drop=True)
    with threadpool_limits(limits=1):
        pred,values=load(meta("dev"),sample)
        estimate(sample,ids,values)
        sensitivity(sample,pred,values)
