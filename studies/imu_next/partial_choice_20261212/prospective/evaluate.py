"""Frozen extremum-match evaluation on recordings excluded from all classification cohorts."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from design import PRIVATE, meta
from extrema import matches
from audit_extrema import audit

LEVELS=(0,1,20,36,52,83,84)
METRICS=["queries","alert","unique_correct","wrong_candidate","unique_wrong","tie","no_source_hit"]


def load_clean(cache):
    folder=cache/PRIVATE/"prospective"
    table=pd.read_csv(folder/"members.csv")
    assert table.gap.min()>=600 and table.groupby("person").timestamp.diff().min()>=600
    assert len(table)==720 and table.person.nunique()==60
    signals=[]
    reasons=[]
    errors=[]
    for i,row in enumerate(table.itertuples(index=False)):
        x=pd.read_csv(folder/"raw"/f"{i:04}.dat",header=None).dropna(axis=1,how="all").to_numpy()
        diff=np.nan
        if x.shape[1]!=13:
            reason="shape"
        elif not np.isfinite(x).all():
            reason="nonfinite"
        else:
            diff=abs(x[:,0].mean()-row.mean_mfcc0)
            if diff>1e-4:
                reason="mean_mismatch"
            else:
                reason="short" if len(x)<257 else "ok"
        signals.append(x[:257] if reason=="ok" else None)
        reasons.append(reason)
        errors.append(diff)
    table["quality"]=reasons
    table["error"]=errors
    table["in_development"]=table.person.isin(meta("dev").person).astype(int)
    rng=np.random.default_rng(121202)
    triads=[]
    for pid,group in table[table.quality=="ok"].groupby("person"):
        ix=rng.permutation(group.index)
        triads.extend(ix[:3*(len(ix)//3)].reshape(-1,3))
    keep=np.array(triads).ravel()
    assert len(keep)==len(np.unique(keep))
    table["used"]=table.index.isin(keep).astype(int)
    table.to_csv(folder/"quality.csv",index=False)
    pop=table.iloc[keep].reset_index(drop=True)
    assert (pop.person.to_numpy().reshape(-1,3)==pop.person.to_numpy().reshape(-1,3)[:,:1]).all()
    flow=table.groupby(["platform","in_development","quality","used"],as_index=False).agg(
        people=("person","nunique"),recordings=("person","size"),max_error=("error","max"))
    flow.to_csv(HERE/"flow.csv",index=False)
    print("Eligible",len(pop),"people",pop.person.nunique(),"platforms",pop.platform.value_counts().to_dict(),
          "outside earlier development cohort",pop.query("in_development==0").person.nunique(),flush=True)
    return pop,np.stack([signals[i] for i in keep])


def crosscheck(query,bank,rare,source):
    hits=matches(query,bank,rare)
    top=hits.max(axis=1)
    count=(hits>=2).sum(axis=1)
    unique=(hits==top[:,None]).sum(axis=1)==1
    winner=np.where((top>=2)&unique,hits.argmax(axis=1),-1)
    direct=audit(bank[:,26:],query[:,26:],drop_repeats=rare)
    np.testing.assert_array_equal(winner,direct.reference_row)
    np.testing.assert_array_equal(count,direct.candidates)
    np.testing.assert_array_equal(top,direct.votes)
    np.testing.assert_array_equal((top>=2)&~unique,direct.tie)
    positive=source>=0
    excluded=(np.flatnonzero(positive),source[positive])
    same=np.zeros(len(query),bool)
    same[positive]=hits[excluded]>=2
    hits[excluded]=0
    good=positive&(winner==source)
    wrong=(winner>=0)&~good
    tied=(top>=2)&~unique
    assert ((top>=2)==(good|wrong|tied)).all()
    return np.column_stack((np.ones(len(query)),top>=2,good,(hits>=2).any(axis=1),
                            wrong,tied,positive&~same)).astype(int)


def evaluate(pop,raw):
    needed={0,87,173}
    for h in LEVELS[1:]:
        needed.update([84-h,89+h])
    blocks={}
    for start in needed:
        z=raw[:,start:start+84,:]
        assert z.shape==(len(pop),84,13)
        blocks[start]=np.column_stack([f(z,axis=1) for f in (np.mean,np.std,np.min,np.max)]).astype(np.float32)
    groups=np.arange(len(pop)).reshape(-1,3)
    background=np.stack([blocks[s] for s in (0,87,173)],axis=1)
    who=pop.person.to_numpy()
    rows=[]
    for r in range(3):
        a,b,c=np.roll(groups,-r,axis=1).T
        for edge,q in enumerate((0,173)):
            test=blocks[q][np.r_[a,b]]
            for h in LEVELS:
                start=87 if h==0 else (84-h if edge==0 else 89+h)
                assert len(set(range(q,q+84)) & set(range(start,start+84)))==h
                bank=np.concatenate((blocks[start][a,None,:],background[c]),axis=1).reshape(-1,52)
                truth=np.full(2*len(a),-1)
                if h:
                    truth[:len(a)]=np.arange(len(a))*4
                for rare in (False,True):
                    hits=crosscheck(test,bank,rare,truth)
                    tag=dict(rotation=r,edge=edge,h=h,bank=len(bank),rule="unique" if rare else "raw")
                    for side,idx,result in zip("AB",(a,b),np.split(hits,2)):
                        df=pd.DataFrame(result,columns=METRICS).assign(person=who[idx],side=side,**tag)
                        rows.append(df)
        print("Evaluated rotation",r+1,"of 3",flush=True)
    out=pd.concat(rows,ignore_index=True)
    assert (out.groupby(["edge","h","rule","side"]).size()==len(pop)).all()
    group=["person","rule","edge","h","side"]
    grouped=out.groupby(group,as_index=False)[METRICS].sum()
    grouped.to_csv(HERE/"person_counts.csv",index=False)
    return grouped


def summarize(pop,grouped):
    people=pop[["person","platform","in_development"]].drop_duplicates().sort_values("person")
    cohorts={"all":people.person,"head":people.person,"tail":people.person,
             "android":people.person[people.platform=="android"],
             "iphone":people.person[people.platform=="iphone"],
             "not_in_dev":people.person[people.in_development==0]}
    rng=np.random.default_rng(121203)
    rows=[]
    for name,ids in cohorts.items():
        t=grouped[grouped.person.isin(ids)]
        if name in ("head","tail"):
            t=t[t.edge==int(name=="tail")]
        n=len(ids)
        if not n:
            continue
        w=rng.multinomial(n,np.full(n,1/n),2000)
        for (rule,side,h),g in t.groupby(["rule","side","h"]):
            x=g.groupby("person")[METRICS].sum().loc[ids].to_numpy()
            a=x.sum(axis=0)
            b=w@x
            rates=100*b[:,1:3]/b[:,:1]
            q=np.quantile(rates,[.025,.975],axis=0)
            eligible=side=="A" and h>0
            rows.append(dict(cohort=name,people=n,rule=rule,side=side,h=h,**dict(zip(METRICS,a)),
                             alert_pct=100*a[1]/a[0],alert_low=q[0,0],alert_high=q[1,0],
                             locate_pct=100*a[2]/a[0] if eligible else np.nan,
                             locate_low=q[0,1] if eligible else np.nan,locate_high=q[1,1] if eligible else np.nan,
                             people_wrong_candidate=int((x[:,3]>0).sum()),
                             people_not_located=int((x[:,2]<x[:,0]).sum()) if eligible else np.nan))
    result=pd.DataFrame(rows)
    result.to_csv(HERE/"summary.csv",index=False,float_format="%.10g")
    print("Matched standalone inverted index to exhaustive search for",grouped.queries.sum(),"queries across designs.")


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("cache",type=Path)
    opts=ap.parse_args()
    with threadpool_limits(limits=1):
        population,data=load_clean(opts.cache)
        summarize(population,evaluate(population,data))
