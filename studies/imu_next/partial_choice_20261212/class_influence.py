"""Accounting by class for the fixed full-sample A0 versus A83 choices."""
import numpy as np
import pandas as pd

from design import K, HERE, BALANCED, FINAL, meta, save
from outer import predictions

def main():
    locked = meta("locked")
    y = np.repeat(locked.class_id.to_numpy(),3)
    who = np.repeat(locked.person.to_numpy(),3)
    pred,_=predictions(locked)
    labels=dict(zip(locked.class_id,locked.label))
    scores=pd.read_csv(HERE/"outer_scores.csv").set_index(["regime","policy"])
    previous=pd.read_csv(HERE/"class_f1.csv").set_index(["regime","policy","label"])
    detail, individual = [], []
    for r,regime in enumerate(("known","unseen")):
        if r==0 and BALANCED:
            continue
        a,b="trees128/all/A0","trees128/all/A83"
        for name,method in ((a,"common_g"),(b,"native")):
            assert set(scores.loc[(regime,name),"chosen"].split("|")) == {"trees128/"+method}
        total=scores.loc[(regime,a),"f1"]-scores.loc[(regime,b),"f1"]
        p=pred[r,[1,0]].reshape(2,len(FINAL),-1)
        for c in range(K):
            truth=y==c
            persons=np.unique(who[truth])
            identified=p==c
            hit=identified & truth
            false=identified & ~truth
            f1=200*hit.sum(axis=2)/(identified.sum(axis=2)+truth.sum())
            x,y0=f1.mean(axis=1)
            expected=[previous.loc[(regime,name,labels[c]),"f1"] for name in (a,b)]
            np.testing.assert_allclose([x,y0],expected,atol=1e-7,rtol=0)
            u,v=hit.sum(axis=2).mean(axis=1)
            fp0,fp83=false.sum(axis=2).mean(axis=1)
            d=x-y0
            detail.append(dict(regime=regime,class_id=c,label=labels[c],people=len(persons),
                               records=truth.sum()//3,windows=truth.sum(),A0=x,A83=y0,delta=d,
                               tp_A0=u,tp_A83=v,fp_A0=fp0,fp_A83=fp83,
                               contribution=d/K,net_percent=100*d/(K*total) if total else np.nan,
                               remaining=(K*total-d)/(K-1),positive_seeds=(f1[0]>f1[1]).sum(),
                               negative_seeds=(f1[0]<f1[1]).sum()))
            for person in persons:
                target=truth & (who==person)
                own=hit[:,:,target].sum(axis=2)
                individual.append(dict(regime=regime,class_id=c,label=labels[c],person=person,
                                       records=target.sum()//3,windows=target.sum(),tp_A0=own[0].mean(),
                                       tp_A83=own[1].mean(),positive_seeds=(own[0]>own[1]).sum(),
                                       negative_seeds=(own[0]<own[1]).sum()))
        np.testing.assert_allclose(sum(t["contribution"] for t in detail if t["regime"]==regime),
                                   total,atol=1e-7,rtol=0)
    save(pd.DataFrame(detail),"class_influence.csv")
    save(pd.DataFrame(individual),"class_person_hits.csv")


if __name__=="__main__":
    main()
