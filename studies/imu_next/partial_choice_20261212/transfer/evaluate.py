"""Report fresh tests without selection, class support, and paired participant sensitivity."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from train import HERE, BRANCHES, MATCHED, NEW, K, meta, tests
from bootstrap import score_weighted
from design import macro, weights

REGIMES = ("full","held_person")
PARTS = ("seen","new_pair")


def write(rows,name):
    pd.DataFrame(rows).to_csv(HERE/(name+".csv"),index=False,float_format="%.10g")


def f1_by_class(y,pred):
    rows = []
    for c in range(K):
        positive = pred==c
        correct = positive & (y==c)
        tp = correct.sum(axis=-1)
        expected = (y==c).sum()
        assigned = positive.sum(axis=-1)
        rows.append(200*tp/np.maximum(1,expected+assigned))
    return np.stack(rows,axis=-1)


def support(dev,test):
    # Define support once from the full original development set, never from scores.
    old = pd.MultiIndex.from_frame(dev[["person","class_id"]])
    new = pd.MultiIndex.from_frame(test[["person","class_id"]])
    which = np.where(new.isin(old),"seen",np.where(test.person.isin(dev.person),"new_pair","new_person"))
    np.testing.assert_array_equal(which,test.status)
    ref = dict(zip(dev.class_id,dev.label))
    assert test.label.eq(test.class_id.map(ref)).all()


def point_stats(y,p):
    pred = p.reshape(len(NEW),-1)
    truth = np.repeat(y,3)
    individual = f1_by_class(truth,pred)
    s = macro(truth,pred)
    np.testing.assert_allclose(s,individual.mean(axis=1))
    a,b,c = p.transpose(2,0,1)
    tie = (a!=b)&(b!=c)&(a!=c)
    voted = np.where(a==c,a,b)
    assert np.array_equal(voted[tie],b[tie])
    score = dict(f1=s.mean(),first20=s[:20].mean(),last20=s[20:].mean(),
                 accuracy=100*(pred==truth).mean(),record_f1=macro(y,voted).mean(),
                 three_way_tie=100*tie.mean())
    return score,s,individual


def general(dev,test):
    with np.load(HERE/"regular.npz") as z:
        np.testing.assert_array_equal(z["record"],test.record)
        np.testing.assert_array_equal(z["branches"],BRANCHES)
        np.testing.assert_array_equal(z["seeds"],NEW)
        pred,train = z["pred"],z["training"]
        perm=z["shuffle"]
    code=K*dev.person.to_numpy()
    np.testing.assert_array_equal(np.sort(code+perm,axis=1),
                                  np.tile(np.sort(code+dev.class_id.to_numpy()),(len(NEW),1)))
    reports, classes, group, seed_scores, check = [], [], [], [], []
    for panel,m in enumerate(train):
        d = dev[dev.fold!=panel-1]
        for j,name in enumerate(BRANCHES):
            reports.append(dict(panel=panel-1,model=name,people=d.person.nunique(),records=len(d),
                                classes=d.class_id.nunique(),mean_training_f1=m[:,j].mean(),
                                mean_changed_recordings=(perm[:,d.index]!=d.class_id.to_numpy()).sum(axis=1).mean()
                                if name=="shuffle" else 0))
    write(reports,"training")
    reports=[]
    eligible=(test.status!="new_person").to_numpy()
    subs={"all":eligible, "seen":test.status.to_numpy()=="seen","new_pair":test.status.to_numpy()=="new_pair",
          "later_all":eligible & (test.later_all.to_numpy()==1), "new_person":~eligible}
    for platform in ("android","iphone"):
        for tag in ("all",*PARTS):
            subs[platform+"_"+tag]=subs[tag] & (test.platform.to_numpy()==platform)
    ys=test.class_id.to_numpy()
    names = dict(zip(dev.class_id,dev.label))
    for r,regime in enumerate(REGIMES):
        for tag,keep in subs.items():
            if not keep.any() or (tag=="new_person" and r!=0):
                continue
            t=test[keep]
            y=ys[keep]
            per_seed=[]
            for j,name in enumerate(BRANCHES):
                p=pred[r,:,j][:,keep,:]
                details,score,parts=point_stats(y,p)
                base=dict(regime=regime,subset=tag,model=name)
                nclass=len(np.unique(y))
                reports.append(dict(**base,people=t.person.nunique(),records=len(t),classes=nclass,
                                    supported_f1=details["f1"]*K/nclass,**details))
                per_seed.append(score)
                for k in range(K):
                    use=t[t.class_id==k]
                    missing=0
                    if regime=="held_person":
                        missing=sum(not ((dev.class_id==k)&(dev.fold!=fold)).any() for fold in use.fold)
                    classes.append(dict(**base,class_id=k,label=names[k],people=use.person.nunique(),
                                        records=len(use),untrainable_records=missing,f1=parts[:,k].mean()))
                if tag=="all":
                    test_bits=np.repeat(y,3)
                    for seed in (0,-1):
                        result=f1_score(test_bits,p[seed].ravel(),labels=np.arange(K),average="macro",zero_division=0)*100
                        np.testing.assert_allclose(score[seed],result,atol=1e-10)
                        check.append(dict(**base,seed=NEW[seed],score=score[seed],sklearn=result))
            for k,seed in enumerate(NEW):
                seed_scores.append(dict(regime=regime,subset=tag,seed=seed,
                                        **dict(zip(BRANCHES,np.array(per_seed)[:,k]))))
            for who,ind in t.groupby("person").groups.items():
                p=pred[r][:,:,ind,:]
                correct=100*(p==ys[ind,None]).mean(axis=(0,2,3))
                group.append(dict(regime=regime,subset=tag,person=who,records=len(ind),
                                  **dict(zip(BRANCHES,correct))))
    write(reports,"scores")
    write(classes,"class_scores")
    write(group,"person_accuracy")
    write(seed_scores,"seeds")
    write(check,"verification_f1")
    main=test[eligible]
    people,w=weights(main)
    pi=np.repeat(np.searchsorted(people,main.person),3)
    y=np.repeat(main.class_id.to_numpy(),3)
    scores=pred[:,:,:,eligible,:]
    flat=scores.reshape(2,len(NEW),len(BRANCHES),-1)
    real=macro(y,flat)
    draw,absent=score_weighted(y,pi,w.astype(np.float32),flat)
    b=draw.mean(axis=2)
    offsets=np.abs((b[:,:,:1]-b[:,:,1:3])-
                   (real[:,:,:1]-real[:,:,1:3]).mean(axis=1))
    radius=np.quantile(offsets.max(axis=(1,2)),.95)
    contrasts=[]
    for r,regime in enumerate(REGIMES):
        for j in range(1,len(BRANCHES)):
            seed=real[r,:,0]-real[r,:,j]
            z=b[:,r,0]-b[:,r,j]
            q=seed.mean()
            width=radius if j<=2 else np.nan
            contrasts.append(dict(regime=regime,first="common_g",second=BRANCHES[j],delta=q,
                                  seed_positive=(seed>1e-10).sum(),seed_negative=(seed<-1e-10).sum(),
                                  first20=seed[:20].mean(),last20=seed[20:].mean(),
                                  draws=len(w),draws_missing_class=(absent>0).sum(),
                                  simultaneous_low=q-width,simultaneous_high=q+width,
                                  p025=np.quantile(z,.025),p975=np.quantile(z,.975)))
    write(contrasts,"contrasts")
    print("Fixed natural tests",len(main),"records,",len(people),"development participants")
    print(pd.DataFrame(contrasts).iloc[:,[0,2,3,4,9,10]].round(3).to_string(index=False))


def summarize_history(dev,test):
    # Two input scalings, no own history (0) / history substituted in place of donors (1).
    donors=pd.read_csv(HERE/"donors.csv")
    successful=donors.groupby("person").same_platform.min()
    persons = np.sort(test.person.unique())
    shape=(len(NEW),2,2,len(test),3)
    full=np.full(shape,-1,np.int8)
    per,steps,checks=[],[],[]
    for who in persons:
        mask=test.person.to_numpy()==who
        target=test[mask]
        his=dev[dev.person==who]
        y=target.class_id.to_numpy()
        with np.load(HERE/"history"/f"person_{who:02}.npz") as z:
            np.testing.assert_array_equal(z["record"],target.record)
            np.testing.assert_array_equal(z["seeds"],NEW)
            np.testing.assert_array_equal(z["branches"],MATCHED)
            p,mass,true=z["pred"],z["history_probability"],z["truth_probability"]
            base,own=z["without"],z["with_person"]
        assert set(dev.person.iloc[base]).isdisjoint([who])
        assert (dev.class_id.to_numpy()[base]==dev.class_id.to_numpy()[own]).all()
        assert (dev.person.to_numpy()[own]==who).sum(axis=1).min()==len(his)
        novel=target[target.status=="new_pair"].class_id.unique()
        unchanged=np.isin(dev.class_id.to_numpy()[base],novel)
        assert (own[:,unchanged]==base[unchanged]).all()
        checks.append(dict(person=who,training_records=len(base),changed_rows_per_seed=len(his),
                           changed_labels=0,all_same_platform=successful[who],
                           unseen_activity_rows_unchanged=int(unchanged.sum()),records=len(y),
                           seen=(target.status=="seen").sum(),new_pair=(target.status=="new_pair").sum()))
        full[:,:,:,mask,:]=p
        metrics={"accuracy":100*(p==y[:,None]),"prior_choice":100*np.isin(p,his.class_id),
                 "prior_probability":mass,"true_probability":true}
        for j,method in enumerate(MATCHED):
            for subset in PARTS:
                use=target.status.to_numpy()==subset
                if not use.any():
                    continue
                row=dict(person=who,method=method,subset=subset,records=int(use.sum()),
                         same_platform=int(successful[who]))
                for name,v in metrics.items():
                    values=v[:,j][:,:,use,:].mean(axis=(2,3),dtype=np.float64)
                    row[name+"_without"],row[name+"_with"]=values.mean(axis=0)
                    row[name+"_delta"]=(values[:,1]-values[:,0]).mean()
                    for k,seed in enumerate(NEW):
                        steps.append(dict(person=who,method=method,subset=subset,metric=name,
                                          seed=seed,delta=values[k,1]-values[k,0]))
                per.append(row)
    assert full.min()>=0
    write(checks,"matched_support")
    write(per,"matched_people")
    pooled,detail=[],[]
    truth=test.class_id.to_numpy()
    for subset in ("all",*PARTS):
        keep=(test.status==subset).to_numpy() if subset!="all" else np.ones(len(test),bool)
        for j,method in enumerate(MATCHED):
            for h,status in enumerate(("without","with")):
                p=full[:,j,h][:,keep,:]
                scores,_,parts=point_stats(truth[keep],p)
                nclass=len(np.unique(truth[keep]))
                pooled.append(dict(subset=subset,method=method,history=status,people=test[keep].person.nunique(),
                                   records=keep.sum(),classes=nclass,supported_f1=scores["f1"]*K/nclass,**scores))
                for c in range(K):
                    use=truth[keep]==c
                    if use.any():
                        detail.append(dict(subset=subset,method=method,history=status,
                                           label=dev.loc[dev.class_id==c,"label"].iloc[0],records=use.sum(),
                                           people=test[keep&(truth==c)].person.nunique(),
                                           f1=parts[:,c].mean(),accuracy=100*(p[:,use,:]==c).mean()))
    write(pooled,"matched_scores")
    write(detail,"matched_classes")
    steps=pd.DataFrame(steps)
    both=np.array([w for w in persons if test.loc[test.person==w,"status"].nunique()==2])
    summaries,seeds=[],[]
    samples={"both":both,"same_platform":both[successful.loc[both].to_numpy()==1]}
    for platform in ("android","iphone"):
        samples[platform]=np.intersect1d(both,test.loc[test.platform==platform,"person"])
    for select,ids in samples.items():
        n=len(ids)
        if n<1:
            continue
        rng=np.random.default_rng(121207)
        weights=rng.multinomial(n,np.full(n,1/n),size=2000)/n
        for metric,t in steps[steps.person.isin(ids)].groupby("metric"):
            groups=[]
            for method in MATCHED:
                stats=t[t.method==method].pivot(index=["person","seed"],columns="subset",values="delta")
                mat=stats[list(PARTS)].to_numpy().reshape(n,len(NEW),2)
                groups.append(np.dstack((mat,mat[:,:,0]-mat[:,:,1])))
            for name,v in zip((*MATCHED,"native_minus_g"),[*groups,groups[1]-groups[0]]):
                pop=v.mean(axis=1)
                byseed=v.mean(axis=0)
                state=pop.mean(axis=0)
                b=weights@pop
                width=np.quantile(np.abs(b-state).max(axis=1),.95) if (
                    select=="both" and metric=="accuracy" and name=="common_g") else np.nan
                for c,label in enumerate((*PARTS,"seen_minus_new")):
                    q=state[c]
                    summaries.append(dict(sample=select,method=name,metric=metric,contrast=label,
                                          people=n,point=q,simultaneous_low=q-width,simultaneous_high=q+width,
                                          p025=np.quantile(b[:,c],.025),p975=np.quantile(b[:,c],.975),
                                          people_positive=(pop[:,c]>1e-9).sum(),people_negative=(pop[:,c]<-1e-9).sum(),
                                          seed_positive=(byseed[:,c]>1e-9).sum(),seed_negative=(byseed[:,c]<-1e-9).sum()))
                    for k,seed in enumerate(NEW):
                        seeds.append(dict(sample=select,method=name,metric=metric,contrast=label,seed=seed,
                                          mean=byseed[k,c]))
    write(summaries,"matched_effects")
    write(seeds,"matched_seeds")
    print(pd.DataFrame(summaries).query("sample=='both' and method=='common_g'").round(3).to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("stage",choices=("regular","history"))
    opts=parser.parse_args()
    d,t=meta("dev"),tests()
    support(d,t)
    with threadpool_limits(limits=2):
        if opts.stage=="regular":
            general(d,t)
        else:
            summarize_history(d,t[t.status!="new_person"].reset_index(drop=True))
