"""Gross gains/losses and paired person/forest sensitivity from existing four-way predictions."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from source_scores import load, MATCHED, NEW, HERE, PARTS, write, tests, meta, eligible

ROUTES = {"history":((0,3),), "audio":((0,1),(2,3)), "motion_location":((0,2),(1,3))}
STATES = ("right","wrong_prior","wrong_other")


def raw_change(d,t,p):
    prior = np.zeros_like(p,dtype=bool)
    for pid,ix in t.groupby("person").indices.items():
        prior[:,:,:,ix,:]=np.isin(p[:,:,:,ix,:],d.loc[d.person==pid,"class_id"])
    state=np.where(p==t.class_id.to_numpy()[:,None],0,np.where(prior,1,2))
    result={}
    for term,pairs in ROUTES.items():
        changes=np.stack([3*state[:,:,a]+state[:,:,b] for a,b in pairs])
        result[term]=np.stack([(changes==i).mean(axis=(0,-1))*100 for i in range(9)],axis=-1)
        np.testing.assert_allclose(result[term].sum(axis=-1),100.,atol=1e-8)
    return result


def subject_means(arr,t,ids,mask):
    return np.stack([arr[:,:,mask & (t.person.to_numpy()==pid)].mean(axis=2) for pid in ids])


def statistic(who,seed,mat):
    # Independently resample the two crossed dimensions, preserving methods, donors and support pairs.
    return np.einsum("bi,bs,is...->b...",who,seed,mat,optimize=True)


def compare(d,t,people):
    stored=pd.read_csv(HERE/"source_effects.csv").query("metric=='accuracy'").set_index(
        ["method","subset","term"])["mean"]
    pred,_=load(d,t)
    n,k=len(people),len(NEW)
    rng=np.random.default_rng(121210)
    w=rng.multinomial(n,np.full(n,1/n),size=2000)/n
    s=rng.multinomial(k,np.full(k,1/k),size=2000)/k
    flows,checks=[],[]
    for term,arr in raw_change(d,t,pred).items():
        subsets=[]
        for key in PARTS:
            table=subject_means(arr,t,people,t.status.to_numpy()==key)
            rates=table.mean(axis=(0,1))
            effect=table[...,3]+table[...,6]-table[...,1]-table[...,2]
            subsets.append(effect)
            for j,m in enumerate(MATCHED):
                np.testing.assert_allclose(effect[:,:,j].mean(),stored[m,key,term],atol=1e-7)
                row=dict(method=m,term=term,subset=key,people=n,records=int((t.status==key).sum()))
                flows.append(dict(**row,before_right=rates[j,:3].sum(),after_right=rates[j,::3].sum(),
                                  recovered=rates[j,[3,6]].sum(),lost=rates[j,1:3].sum(),
                                  net=effect[:,:,j].mean(),
                                  **{f"{a}_to_{b}":rates[j,3*i+h] for i,a in enumerate(STATES)
                                     for h,b in enumerate(STATES)}))
        v=np.stack([*subsets,subsets[0]-subsets[1]],axis=-1)
        v=np.concatenate((v,v[:,:,1:2]-v[:,:,:1]),axis=2)
        pop=v.mean(axis=1)
        loo=(pop.sum(axis=0)-pop)/(n-1)
        a=np.tensordot(w,pop,axes=1)
        b=np.tensordot(s,v.mean(axis=0),axes=1)
        c=statistic(w,s,v)
        for ix in (0,1000,1999):
            np.testing.assert_allclose(c[ix],(v*w[ix,:,None,None,None]*s[ix,None,:,None,None]).sum(axis=(0,1)),
                                       atol=1e-9)
        for j,m in enumerate((*MATCHED,"native_minus_g")):
            for h,subset in enumerate((*PARTS,"seen_minus_new")):
                delete=loo[:,j,h]
                row=dict(method=m,term=term,subset=subset,people=n,seeds=k,point=pop[:,j,h].mean(),
                         positive_people=int((pop[:,j,h]>1e-9).sum()),
                         negative_people=int((pop[:,j,h]<-1e-9).sum()),
                         loo_min=delete.min(),loo_max=delete.max(),
                         person_dropped_min=people[delete.argmin()],person_dropped_max=people[delete.argmax()])
                for label,u in (("people",a),("seed",b),("joint",c)):
                    row[label+"_low"],row[label+"_high"]=np.quantile(u[:,j,h],[.025,.975])
                checks.append(row)
    write(flows,"source_transitions")
    write(checks,"source_resample")
    print(pd.DataFrame(flows).query("method=='common_g'")[
        ["term","subset","recovered","lost","net","right_to_wrong_prior","right_to_wrong_other"]]
          .round(3).to_string(index=False))


if __name__=="__main__":
    t=tests()
    ids=eligible(t)
    with threadpool_limits(limits=1):
        compare(meta("dev"),t[t.person.isin(ids)].reset_index(drop=True),ids)
