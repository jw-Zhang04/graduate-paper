"""Outer scoring for fixed widths. Candidate and selection scores always use the same width."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import f1_score

from train_width import HERE,WIDTHS,END,PANELS,SEEDS,METHODS,meta,macro,path,tables,reference
from choose_width import RULES,verify,write,BOOT,DELETE,pick
from bootstrap import counts,support,as_f1,draws
from outer import route_one
from design import K,DRAWS


def read(t):
    output=np.full((2,3,3,len(END),len(t),3),-1,np.int8)
    fits=[]
    for f in PANELS:
        ix=np.flatnonzero((t.fold.to_numpy()==f)|(f==-1))
        with np.load(path("outer",f)) as z:
            for field,q in (("seeds",END),("methods",METHODS),("widths",WIDTHS),
                            ("idx",ix),("record",t.record.to_numpy()[ix])):
                np.testing.assert_array_equal(z[field],q)
            dest=output[int(f>=0)]
            assert (dest[...,ix,:]==-1).all()
            dest[...,ix,:]=z["pred"]
            training=z["training"]
            for h,length in enumerate(WIDTHS):
                for u,method in enumerate(METHODS):
                    fits.append(dict(panel=f,width=length,method=method,
                                     mean_training_f1=training[h,u].mean()))
    assert output.min()>=0
    np.testing.assert_array_equal(output[:,0,:2],reference())
    write("outer_training",fits)
    return output


def rescore(dev,t,p,people,w,routes):
    # Unlike outer.grouped, a test batch can have no observations on some development participants.
    lookup=dev.drop_duplicates("person").sort_values("person")
    np.testing.assert_array_equal(lookup.person,people)
    folds=lookup.fold.to_numpy()
    pi=np.repeat(np.searchsorted(people,t.person),3)
    np.testing.assert_array_equal(folds[pi],np.repeat(t.fold.to_numpy(),3))
    y=np.repeat(t.class_id.to_numpy(),3)
    hist=counts(y,pi,len(people),p.reshape(-1,len(y))).reshape(len(people),-1)
    actual=w@support(y,pi,len(people))
    score=np.empty((2,len(w),len(RULES)))
    for first in range(0,len(w),64):
        sl=slice(first,first+64)
        chunk=w[sl]
        n=len(chunk)
        totals=np.zeros((2,n,len(RULES),len(END),2,K),np.float32)
        for f in range(len(routes)):
            use=(len(routes)==1)|(folds==f)
            pooled=(chunk[:,use]@hist[use]).reshape(n,3,len(END),2,K)
            totals[0]+=pooled[:,routes[f,0]]
            totals[1]+=pooled[np.arange(n)[:,None],routes[f,sl]]
        for i in range(2):
            s=as_f1(totals[i].reshape(n,-1,2,K),actual[sl])
            score[i,sl]=s.reshape(n,len(RULES),len(END)).mean(axis=-1)
    np.testing.assert_allclose(score[0,0],score[1,0])
    for k in [0,1,11,100,1999,len(w)-1]:
        direct=route_one(t,p,routes[:,k]).reshape(len(RULES),len(END),-1)
        if k==0:
            raw=macro(y,direct)
            np.testing.assert_allclose(score[1,0],raw.mean(axis=-1),atol=1e-8)
        for i in (0,1,4,5):
            # Verify one complete mean against a weighted sklearn replay on two nontrivial draws.
            if k not in (1,1999):
                continue
            expected=np.mean([100*f1_score(y,v,sample_weight=w[k,pi],labels=np.arange(K),average="macro",
                                           zero_division=0) for v in direct[i]])
            np.testing.assert_allclose(expected,score[1,k,i],atol=1e-8)
    return score,raw,(actual==0).sum(axis=1)


def analyze():
    verify()
    dev=meta("dev")
    t=tables()[-1]
    people,w=draws(dev)
    with np.load(HERE/"selection.npz") as z:
        np.testing.assert_array_equal(z["weights"],w)
        np.testing.assert_array_equal(z["people"],people)
        np.testing.assert_array_equal(z["seeds"],SEEDS)
        routes=z["chosen"]
        np.testing.assert_array_equal(pick(z["scores"]),routes)
    pred=read(t)
    summary,detail,estimates,stability=[],[],[],[]
    for r,name in enumerate(("known","held_person")):
        for h,width in enumerate(WIDTHS):
            route=routes[:1,h] if r==0 else routes[1:,h]
            for batch in ("original","additional"):
                mask=t.batch.to_numpy()==batch
                sample=t[mask].reset_index(drop=True)
                test=pred[r,h][:,:,mask]
                s,byseed,missing=rescore(dev,sample,test,people,w,route)
                meta_row=dict(regime=name,batch=batch,width=width,people=sample.person.nunique(),
                              records=len(sample),missing_draws=int((missing[BOOT]>0).sum()))
                for j,rule in enumerate(RULES):
                    fitted=" / ".join(METHODS[a] for a in route[:,0,j])
                    a,b=np.quantile(s[1,BOOT,j],[.025,.975])
                    summary.append(dict(**meta_row,rule=rule,choice=fitted,score=s[1,0,j],p025=a,p975=b))
                    detail.extend(dict(**meta_row,rule=rule,seed=k,score=x) for k,x in zip(END,byseed[j]))
                for first,second in (("all_B","all_A"),("g_rms_B","g_rms_A"),
                                     ("all_A","common_g"),("all_B","common_g"),("native","common_g")):
                    i,j=RULES.index(first),RULES.index(second)
                    same=(route[:,:,i]==route[:,:,j]).all(axis=0)
                    values=s[:,:,i]-s[:,:,j]
                    delta=byseed[i]-byseed[j]
                    np.testing.assert_allclose(values[1,same],0.,atol=1e-8)
                    lo,hi=np.quantile(values[1,BOOT],[.025,.975])
                    fl,fh=np.quantile(values[0,BOOT],[.025,.975])
                    estimates.append(dict(**meta_row,first=first,second=second,point=delta.mean(),
                                          p025=lo,p975=hi,fixed_low=fl,fixed_high=fh,
                                          loo_min=values[1,DELETE].min(),loo_max=values[1,DELETE].max(),
                                          same_all_folds=int(same[0]),same_draws=same[BOOT].sum(),
                                          positive_seeds=(delta>1e-9).sum(),negative_seeds=(delta< -1e-9).sum()))
                stability.append(s)
    write("outer_scores",summary)
    write("outer_effects",estimates)
    write("outer_seeds",detail)
    z=np.stack(stability).reshape((2,3,2,2,len(w),len(RULES)))
    np.savez_compressed(HERE/"outer_resample.npz",score=z,rules=RULES,widths=WIDTHS,
                        regimes=["known","held_person"],batches=["original","additional"],
                        selection=["fixed","reselect"],weights=w.astype(np.int16),people=people)
    print(pd.DataFrame(estimates).query("first=='all_B' and second=='all_A'")[
          ["regime","width","batch","point","p025","p975","same_draws"]].round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        analyze()
