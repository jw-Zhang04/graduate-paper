"""Use one unchanged fit on both natural data batches; compare equal person-class support."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from train import NEW,BRANCHES,HERE,PRIVATE,matrices,meta,tests,persist,forest,check_fixed_choices,K
from evaluate import REGIMES,write
from design import weights,macro


def refit(cache,dev,old,current,fresh_pred):
    base=cache/PRIVATE
    x=matrices(base/"dev.npz",dev)
    test=matrices(base/"locked.npz",old)
    fresh=matrices(base/"transfer"/"natural.npz",current)
    out=np.full((2,len(NEW),2,len(old),3),-1,np.int8)
    checked=0
    for panel in range(-1,5):
        r=int(panel>=0)
        sel=(dev.fold!=panel).to_numpy()
        i=((old.fold==panel)|(panel<0)).to_numpy()
        j=((current.fold==panel)|(panel<0)).to_numpy()
        if panel>=0:
            assert set(dev.person[sel]).isdisjoint(set(old.person[i])|set(current.person[j]))
        truth=np.repeat(dev.class_id.to_numpy()[sel],3)
        for m in range(2):
            xt=x[m,sel].reshape(-1,119)
            both=np.concatenate([test[m,i],fresh[m,j]],axis=0).reshape(-1,119)
            for k,seed in enumerate(NEW):
                model=forest(seed,1).fit(xt,truth)
                p=model.predict(both).reshape(-1,3)
                np.testing.assert_array_equal(p[i.sum():],fresh_pred[r,k,m,j])
                out[r,k,m,i]=p[:i.sum()]
                checked+=3*j.sum()
        print("Same fits checked panel",panel,"cumulative fresh predictions",checked,flush=True)
    assert out.min()>=0 and checked==2*len(NEW)*2*len(current)*3
    persist(HERE/"bridge.npz",old_pred=out,record=old.record.to_numpy(),seeds=NEW,
            branches=BRANCHES[:2],checked=checked)
    return out


def weighted(table,p,people,w,equal):
    who=np.repeat(np.searchsorted(people,table.person),3)
    y=np.repeat(table.class_id.to_numpy(),3)
    n=table.groupby(["person","class_id"]).person.transform("size").to_numpy()
    weight=np.repeat(1/(3*n),3) if equal else np.ones(len(y))
    f=p.reshape(-1,len(y))
    kk=K*len(people)
    truth=np.bincount(who*K+y,weights=weight,minlength=kk).reshape(-1,K)
    all_values=np.empty((len(w),len(f)))
    for j in range(0,len(f),64):
        labels=f[j:j+64]
        code=(np.arange(len(labels))[:,None]*kk+who*K+labels)
        wc=np.broadcast_to(weight,code.shape)
        def counts(mask):
            ct=np.bincount(code[mask],weights=wc[mask],minlength=kk*len(labels))
            return ct.reshape(len(labels),-1,K).transpose(1,0,2)
        tp=counts(labels==y)
        den=counts(np.ones_like(labels,bool))+truth[:,None,:]
        a=w@tp.reshape(len(people),-1)
        d=w@den.reshape(len(people),-1)
        score=np.divide(200*a,d,out=np.zeros_like(a),where=d>0)
        all_values[:,j:j+len(labels)]=score.reshape(len(w),len(labels),K).mean(axis=-1)
    for pos in (0,39,80,-1):
        compare=f1_score(y,f[pos],sample_weight=weight,labels=np.arange(K),average="macro",zero_division=0)
        np.testing.assert_allclose(100*compare,all_values[0,pos],atol=1e-9)
    if not equal:
        np.testing.assert_allclose(all_values[0],macro(y,f),atol=1e-9)
    return all_values.reshape(len(w),*p.shape[:3])


def contribution(rows,base,batch,t,outputs,equal,gap):
    # Keep all misclassifications. Contributions refer to terms of the same 15-class F1.
    n=t.groupby(["person","class_id"]).person.transform("size").to_numpy()
    weight=np.repeat(1/(3*n),3) if equal else np.ones(len(t)*3)
    y=np.repeat(t.class_id.to_numpy(),3)
    p=outputs.reshape(len(NEW),2,-1)
    parts=[]
    for label in range(K):
        hits=(p==label)
        tp=((hits & (y==label))*weight).sum(axis=-1)
        den=weight[y==label].sum()+(hits*weight).sum(axis=-1)
        scores=np.divide(200*tp,den,out=np.zeros_like(tp),where=den>0).mean(axis=0)
        v=(scores[0]-scores[1])/K
        use=t[t.class_id==label]
        rows.append(dict(**base,batch=batch,class_id=label,people=use.person.nunique(),
                         records=len(use),g=scores[0],native=scores[1],contribution=v))
        parts.append(v)
    np.testing.assert_allclose(sum(parts),gap,atol=1e-8)


def compare(old,current,p1,p2):
    rows,details,classes_by_batch=[],[],[]
    for tag in ("all","common_raw","common","common_strict"):
        equal=tag in ("common","common_strict")
        eligible=current.status!="new_person"
        cutoff=(old.hour_apart.eq(1)&old.different_bout.eq(1)) if tag=="common_strict" else old.person.notna()
        keys=["person","class_id"]
        id1,id2=[pd.MultiIndex.from_frame(t[keys]) for t in (old,current)]
        if tag!="all":
            joint=id1[cutoff].intersection(id2[eligible])
            cutoff=cutoff&id1.isin(joint)
            eligible=eligible&id2.isin(joint)
        u=old[cutoff];v=current[eligible]
        people,raw=weights(pd.concat([u,v]))
        w=np.vstack((np.ones(len(people)),raw))
        if tag!="all":
            assert u.groupby(keys).ngroups==v.groupby(keys).ngroups==len(joint)
        pa=weighted(u,p1[:,:,:,cutoff,:],people,w,equal)
        pb=weighted(v,p2[:,:,:,eligible,:],people,w,equal)
        for r,regime in enumerate(REGIMES):
            first,second=pa[:,r].mean(axis=1),pb[:,r].mean(axis=1)
            h=pa[0,r,:,0]-pa[0,r,:,1]
            k=pb[0,r,:,0]-pb[0,r,:,1]
            changes=(first[:,0]-first[:,1],second[:,0]-second[:,1])
            new_minus_old=changes[1]-changes[0]
            base=dict(regime=regime,comparison=tag)
            for j,seed in enumerate(NEW):
                details.append(dict(**base,seed=seed,old_gap=h[j],new_gap=k[j],shift=k[j]-h[j]))
            for which,t,x,delta in zip(("original","additional"),(u,v),(first,second),changes):
                groups=t.groupby(keys).ngroups
                classes=t.class_id.nunique()
                output=p1[r][:,:,cutoff,:] if which=="original" else p2[r][:,:,eligible,:]
                contribution(classes_by_batch,base,which,t,output,equal,delta[0])
                rows.append(dict(**base,batch=which,people=t.person.nunique(),groups=groups,records=len(t),
                                 classes=classes,g=x[0,0],native=x[0,1],gap=delta[0],
                                 supported_g=x[0,0]*K/classes,supported_native=x[0,1]*K/classes,
                                 p025=np.quantile(delta[1:],.025),p975=np.quantile(delta[1:],.975),
                                 new_minus_old=new_minus_old[0],shift_low=np.quantile(new_minus_old[1:],.025),
                                 shift_high=np.quantile(new_minus_old[1:],.975),
                                 negative_shifts=(k<h-1e-9).sum(),positive_shifts=(k>h+1e-9).sum()))
    write(rows,"bridge")
    write(details,"bridge_seeds")
    write(classes_by_batch,"bridge_classes")
    print(pd.DataFrame(rows)[["regime","comparison","batch","records","gap","new_minus_old","shift_low","shift_high"]]
          .round(4).to_string(index=False))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("cache",type=Path)
    ap.add_argument("--replay",action="store_true")
    args=ap.parse_args()
    check_fixed_choices()
    dev,old,current=meta("dev"),meta("locked"),tests()
    with np.load(HERE/"regular.npz") as a:
        np.testing.assert_array_equal(NEW,a["seeds"])
        np.testing.assert_array_equal(BRANCHES,a["branches"])
        np.testing.assert_array_equal(current.record,a["record"])
        fresh=a["pred"][:,:,:2]
    with threadpool_limits(limits=1):
        if args.replay:
            with np.load(HERE/"bridge.npz") as b:
                np.testing.assert_array_equal(old.record,b["record"])
                np.testing.assert_array_equal(NEW,b["seeds"])
                paired=b["old_pred"]
        else:
            paired=refit(args.cache,dev,old,current,fresh)
        compare(old,current,paired,fresh)
