"""Choose within each preassigned context length before looking at its test results."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from train_width import HERE,ROOT,SEEDS,METHODS,WIDTHS,PANELS,path,meta,macro
from bootstrap import draws,score_weighted
from design import CANDIDATES,DRAWS
from select_model import best

REGIONS=("A","B")
RULES=tuple(f"{family}_{region}" for family in CANDIDATES for region in REGIONS)+METHODS
BOOT=slice(1,1+DRAWS)
DELETE=slice(1+DRAWS,None)


def write(name,rows):
    pd.DataFrame(rows).to_csv(HERE/f"{name}.csv",index=False,float_format="%.12g")


def read(dev,panel):
    idx=np.flatnonzero(dev.fold.to_numpy()!=panel)
    with np.load(path("inner",panel)) as z:
        for field,q in (("methods",METHODS),("seeds",SEEDS),("widths",WIDTHS),("idx",idx),
                        ("record",dev.record.to_numpy()[idx])):
            np.testing.assert_array_equal(z[field],q)
        p,fit=z["pred"],z["training"]
    assert p.shape==(3,2,3,len(SEEDS),2,len(idx),2)
    return dev.iloc[idx],p,fit


def pick(s):
    # Dimensions preceding method and validation set are carried through untouched.
    out=[]
    for order in CANDIDATES.values():
        for v in range(2):
            vscore=np.take(s[...,v],order,axis=-1)
            out.append(np.asarray(order,dtype=np.int8)[best(vscore)])
    for u in range(3):
        out.append(np.full(s.shape[:-2],u,dtype=np.int8))
    return np.stack(out,axis=-1)


def by_seed(t,p):
    y=np.repeat(t.class_id.to_numpy(),2)
    q=macro(y,p.reshape(*p.shape[:-2],-1)).mean(axis=1)
    return q.transpose(0,2,1,3)  # length, seed, method, validation


def validate_baseline(f,s,route):
    # Reused short-width scores must reconstruct both original candidate sets.
    original=pd.read_csv(ROOT/"choices.csv").query("panel==@f").set_index("policy")
    for r,label in enumerate(RULES[:4]):
        family,region=label.rsplit("_",1)
        row=original.loc[f"trees128/{family}/{region}0"]
        choice=route[0,r]
        assert METHODS[choice]==row.method
        np.testing.assert_allclose(s[0,choice,r%2],row.inner,atol=1e-7)


def overview(f,s,route):
    rows=[]
    for h,width in enumerate(WIDTHS):
        for r,label in enumerate(RULES[:4]):
            rows.append(dict(panel=f,width=width,rule=label,method=METHODS[route[h,r]],
                             score=s[h,route[h,r],r%2],native=s[h,0,r%2],common_g=s[h,1,r%2],
                             rms=s[h,2,r%2],gap=s[h,0,r%2]-s[h,1,r%2]))
    return rows


def verify():
    dev=meta("dev")
    records=[]
    with np.load(HERE/"selection.npz") as z:
        for field,item in (("rules",RULES),("panels",PANELS),("widths",WIDTHS),("methods",METHODS)):
            np.testing.assert_array_equal(z[field],item)
        for j,f in enumerate(PANELS):
            t,p,_=read(dev,f)
            s=by_seed(t,p).mean(axis=1)
            route=pick(s)
            validate_baseline(f,s,route)
            np.testing.assert_array_equal(route,z["chosen"][j,:,0])
            records.extend(overview(f,s,route))
    pd.testing.assert_frame_equal(pd.DataFrame(records),pd.read_csv(HERE/"choices.csv"),
                                  rtol=1e-8,atol=1e-8)
    print("All",len(records),"development selections checked",flush=True)


def effects(scores):
    # (..., width, unit, region) to (..., longer width, A/B/excess)
    gap=scores[...,0,:]-scores[...,1,:]
    delta=gap[...,1:,:]-gap[...,:1,:]
    return np.concatenate([delta,delta[...,:1]-delta[...,1:]],axis=-1)


def people_effects(t,p):
    truth=t.class_id.to_numpy()
    rows=[]
    for person,idx in t.reset_index(drop=True).groupby("person").indices.items():
        acc=100*(p[...,idx,:]==truth[idx,None]).mean(axis=(1,3,5,6))
        q=effects(acc)
        for pos,w in enumerate(WIDTHS[1:]):
            rows.append(dict(person=person,platform=t.iloc[idx].platform.iat[0],width=w,
                             records=len(idx),A=q[pos,0],B=q[pos,1],excess=q[pos,2]))
    write("people",rows)


def summarize(draw,seed,results,details,f):
    value=effects(draw.swapaxes(0,1))
    reference=effects(seed.swapaxes(0,1))
    np.testing.assert_allclose(reference.mean(axis=0),value[0],atol=1e-8)
    radius=np.quantile(abs(value[BOOT,:,2]-value[0,:,2]).max(axis=-1),.95)
    for h,width in enumerate(WIDTHS[1:]):
        for i,metric in enumerate(("A","B","excess")):
            y=value[:,h,i]
            individual=reference[:,h,i]
            interval=radius if i==2 and f==-1 else np.nan
            results.append(dict(panel=f,width=width,metric=metric,point=y[0],
                                simultaneous_low=y[0]-interval,simultaneous_high=y[0]+interval,
                                p025=np.quantile(y[BOOT],.025),p975=np.quantile(y[BOOT],.975),
                                loo_min=y[DELETE].min(),loo_max=y[DELETE].max(),
                                first20=individual[:20].mean(),last20=individual[20:].mean(),
                                positive_seeds=(individual>1e-9).sum(),negative_seeds=(individual< -1e-9).sum()))
            details.extend(dict(panel=f,width=width,metric=metric,seed=k,point=x)
                           for k,x in zip(SEEDS,individual))


def main():
    dev=meta("dev")
    people,w=draws(dev)
    records,stability,contrasts,details,train=[],[],[],[],[]
    resampled,decisions,raw=[],[],[]
    for f in PANELS:
        t,p,fit=read(dev,f)
        y=np.repeat(t.class_id.to_numpy(),2)
        pi=np.repeat(np.searchsorted(people,t.person),2)
        seed=by_seed(t,p)
        s=seed.mean(axis=1)
        route=pick(s)
        validate_baseline(f,s,route)
        records.extend(overview(f,s,route))
        if f==-1:
            people_effects(t,p)
        vals=[]
        for h,length in enumerate(WIDTHS):
            scores=np.zeros((len(w),3,2))
            for d in range(2):
                scores_d,_=score_weighted(y,pi,w,p[h,d].reshape(3,len(SEEDS),2,-1))
                scores+=scores_d.mean(axis=2)/2
            vals.append(scores)
            for u,method in enumerate(METHODS):
                tr=fit[h,:,:,u,:].mean()
                train.append(dict(panel=f,width=length,method=method,train=tr,A=s[h,u,0],B=s[h,u,1]))
        vals=np.stack(vals)
        chosen=pick(vals)
        np.testing.assert_allclose(vals[:,0],s,atol=1e-8)
        np.testing.assert_array_equal(route,chosen[:,0])
        single=pick(seed)
        for h,length in enumerate(WIDTHS):
            for j,name in enumerate(RULES[:4]):
                draws_j=chosen[h,BOOT,j]
                stability.append(dict(panel=f,width=length,rule=name,selected=METHODS[route[h,j]],
                                      same=(draws_j==route[h,j]).sum(),
                                      native=(draws_j==0).sum(),common_g=(draws_j==1).sum(),rms=(draws_j==2).sum(),
                                      single_seed_same=(single[h,:,j]==route[h,j]).sum(),
                                      loo_switched=(chosen[h,DELETE,j]!=route[h,j]).sum()))
        summarize(vals,seed,contrasts,details,f)
        resampled.append(vals)
        decisions.append(chosen)
        raw.append(seed)
    for name,rows in (("choices",records),("stability",stability),("effects",contrasts),
                      ("effect_seeds",details),("training",train)):
        write(name,rows)
    np.savez_compressed(HERE/"selection.npz",people=people,weights=w.astype(np.int16),scores=np.stack(resampled),
                        chosen=np.stack(decisions),raw=np.stack(raw),panels=PANELS,rules=RULES,
                        methods=METHODS,widths=WIDTHS,seeds=SEEDS)
    verify()
    print(pd.DataFrame(records).query("panel==-1 and rule in ['all_A','all_B']").round(3).to_string(index=False))
    print(pd.DataFrame(contrasts).query("panel==-1 and metric=='excess'").round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
