"""Hierarchical error analysis of natural tests with preserved person/activity priors."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from train import HERE, NEW, MATCHED, BRANCHES, K, meta, tests
from context_train import METHODS, grouping, mappings
from evaluate import REGIMES, write, macro

KINDS = ("exact","context_error","family_error","family_correct")


def outcomes(pred, y, fam):
    hit = pred==y[:,None]
    broad = fam[pred]==fam[y[:,None]]
    assert not (hit & ~broad).any()
    errors = np.stack([hit, broad & ~hit, ~broad, broad],axis=-1)
    assert (errors[...,:3].sum(axis=-1)==1).all()
    return errors.mean(axis=-2)*100


def aggregate(pred, target, fam, methods, groups, regimes, suffix):
    # axis order: regime, condition (real vs permuted, or with vs without), seed, model, record, window.
    y=target.class_id.to_numpy()
    assert pred.shape==(len(regimes),2,len(NEW),len(methods),len(y),3)
    assert pred.min()>=0 and pred.max()<K
    summary,persons,byseed,pooled,main=[],[],[],[],[]
    measures=outcomes(pred,y,fam)
    for name,mask in groups.items():
        t=target[mask]
        people=np.sort(t.person.unique())
        n=len(people)
        assert n and len(t)>0
        # Person is the statistical unit. Each contributes once within each subset.
        mat=np.stack([measures[...,mask & (target.person.to_numpy()==i),:].mean(axis=-2)
                      for i in people],axis=0)
        labels=np.repeat(y[mask],3)
        p=pred[...,mask,:].reshape(*pred.shape[:4],-1)
        scores=macro(labels,p)
        nclass=np.unique(labels).size
        w=np.random.default_rng(121209).multinomial(n,np.full(n,1/n),size=2000)/n
        for r,regime in enumerate(regimes):
            base=dict(regime=regime,subset=name,people=n,records=len(t),classes=nclass)
            for j,method in enumerate(methods):
                a,b=scores[r,:,:,j].mean(axis=-1)
                pooled.append(dict(**base,method=method,first=a,second=b,delta=a-b,
                                   supported_first=a*K/nclass,supported_second=b*K/nclass))
            raw=mat[:,r]
            extended=list(methods)
            if suffix=="context":
                incr=raw[:,:,:,methods.index("no_lat")]-raw[:,:,:,methods.index("motion")]
                raw=np.concatenate([raw,incr[:,:,:,None,:]],axis=3)
                extended.append("no_lat_minus_motion")
            for j,method in enumerate(extended):
                values=raw[:,:,:,j]
                mean=values.mean(axis=(0,2))
                diff=values[:,0]-values[:,1]
                pop=diff.mean(axis=1)
                s=diff.mean(axis=0)
                q=pop.mean(axis=0)
                np.testing.assert_allclose(q,mean[0]-mean[1],atol=1e-9)
                np.testing.assert_allclose(q[:3].sum(),0.,atol=1e-9)
                b=w@pop
                for h,metric in enumerate(KINDS):
                    primary=(suffix=="context" and name=="multi" and metric=="exact" and
                             method in ("common_g","no_lat_minus_motion"))
                    if primary:
                        main.append(b[:,h]-q[h])
                    row=dict(**base,method=method,metric=metric)
                    summary.append(dict(**row,first=mean[0,h],second=mean[1,h],delta=q[h],
                                        primary=int(primary),p025=np.quantile(b[:,h],.025),
                                        p975=np.quantile(b[:,h],.975),
                                        people_positive=(pop[:,h]>1e-9).sum(),
                                        people_negative=(pop[:,h]<-1e-9).sum(),
                                        seed_positive=(s[:,h]>1e-9).sum(),
                                        seed_negative=(s[:,h]<-1e-9).sum()))
                    if name in ("multi","all","seen","new_pair","new_context","new_family"):
                        for i,pid in enumerate(people):
                            persons.append(dict(**row,person=pid,count=int((t.person==pid).sum()),
                                                delta=pop[i,h]))
                        for k,seed in enumerate(NEW):
                            byseed.append(dict(**row,seed=seed,delta=s[k,h]))
    if suffix=="context":
        assert len(main)==4
        radius=np.quantile(np.abs(np.stack(main)).max(axis=0),.95)
        for row in summary:
            if row["primary"]:
                row.update(simultaneous_low=row["delta"]-radius,simultaneous_high=row["delta"]+radius)
        print(pd.DataFrame(summary).query("primary==1")[["regime","method","first","second",
              "delta","simultaneous_low","simultaneous_high"]].round(4).to_string(index=False))
    else:
        previous=pd.read_csv(HERE/"matched_effects.csv").query(
            "sample=='both' and metric=='accuracy' and method!='native_minus_g' and contrast!='seen_minus_new'")
        joint=pd.DataFrame(summary).query("metric=='exact'").merge(previous,
                left_on=["method","subset"],right_on=["method","contrast"],validate="1:1")
        assert len(joint)==4
        np.testing.assert_allclose(joint.delta,joint.point,rtol=0,atol=1e-7)
        print(pd.DataFrame(summary).query("method=='common_g' and metric!='family_correct'")[
               ["subset","people","records","metric","first","second","delta"]].round(3).to_string(index=False))
    for rows,label in ((summary,"effects"),(persons,"people"),(byseed,"seeds"),(pooled,"f1")):
        write(rows,suffix+"_"+label)


def fixed(dev,t):
    fam,d,tag=grouping(dev,t)
    with np.load(HERE/"regular.npz") as r, np.load(HERE/"context.npz") as u:
        for z in (r,u):
            np.testing.assert_array_equal(z["record"],t.record)
            np.testing.assert_array_equal(z["seeds"],NEW)
        np.testing.assert_array_equal(r["branches"],BRANCHES)
        np.testing.assert_array_equal(u["branches"],METHODS)
        np.testing.assert_array_equal(u["family"],fam)
        np.testing.assert_array_equal(u["tag"],tag)
        perm=mappings(d,fam)
        np.testing.assert_array_equal(u["permutation"],perm)
        pred=np.stack((r["pred"][:,:,[BRANCHES.index(m) for m in METHODS]],u["pred"]),axis=1)
        fit=u["training"]
    rows=[]
    for i in range(len(fit)):
        use=dev.fold.to_numpy()!=i-1
        changes=(perm[:,use]!=dev.class_id.to_numpy()[use]).sum(axis=1)
        for j,m in enumerate(METHODS):
            rows.append(dict(panel=i-1,method=m,training_records=use.sum(),mean_changed=changes.mean(),
                             min_changed=changes.min(),max_changed=changes.max(),mean_training_f1=fit[i,:,j].mean()))
    write(rows,"context_training")
    groups={"all":tag!="outside","multi":tag=="multi","single":tag=="single",
            "new_context":tag=="new_context","new_family":tag=="new_family"}
    multi=t[tag=="multi"].assign(family=fam[t.loc[tag=="multi","class_id"]])
    check=multi.groupby(["person","family"]).class_id.transform("nunique").ge(2)
    groups["both_multi"]=t.index.isin(multi.index[check])
    assert check.sum()==142 and multi.loc[check,"person"].nunique()==18
    aggregate(pred,t,fam,METHODS,groups,REGIMES,"context")


def history(dev,t):
    # Hold populations fixed for the predeclared mixed-support comparison.
    fam,_,tag=grouping(dev,t)
    count=t[t.status!="new_person"].groupby("person").status.nunique()
    keep=t.person.isin(count[count==2].index).to_numpy()
    t=t[keep].reset_index(drop=True)
    tag=tag[keep]
    assert t.person.nunique()==31 and len(t)==282
    p=np.full((1,2,len(NEW),len(MATCHED),len(t),3),-1,np.int8)
    for who,idx in t.groupby("person").indices.items():
        with np.load(HERE/"history"/f"person_{who:02}.npz") as a:
            np.testing.assert_array_equal(a["seeds"],NEW)
            np.testing.assert_array_equal(a["branches"],MATCHED)
            np.testing.assert_array_equal(a["record"],t.record.to_numpy()[idx])
            # Move the with-person condition to the front.
            p[0][:,:,:,idx,:]=a["pred"][:,:,::-1].transpose(2,0,1,3,4)
    groups={"seen":t.status.to_numpy()=="seen","new_pair":t.status.to_numpy()=="new_pair",
            "new_context":tag=="new_context","new_family":tag=="new_family"}
    aggregate(p,t,fam,MATCHED,groups,("paired",),"history_context")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("stage",choices=("fixed","history"))
    with threadpool_limits(limits=1):
        (fixed if parser.parse_args().stage=="fixed" else history)(meta("dev"),tests())
