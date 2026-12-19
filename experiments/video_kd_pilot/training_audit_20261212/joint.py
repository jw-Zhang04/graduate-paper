"""Crossed seed and group sensitivity with the same draws for every model and contrast."""
import argparse
from itertools import combinations
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from collect import metrics
from partitions import SEEDS
from regroup import OUT, SCHEMES, read_corrected
from source_audit import RESULTS
from uncertainty import DRAWS, get, evaluate_pair

PAIRS=(("kd","shuffle"),("tier","shuffle"),("kd","tier"),("kd","mean"),
       ("low","high"),("quarter","mean"),("tier","matched"),("matched","shuffle"))
FIELDS=("f1","auc")
STAGES=dict(kd="primary",ce="primary",low="hybrid",high="hybrid",quarter="pro",matched="pro")


def weighted(truth,group,margins,weights,fields=FIELDS):
    present,g=np.unique(group,return_inverse=True)
    w=np.ascontiguousarray(weights[:,present])
    h=np.eye(len(present))[g.ravel()]
    p=truth==1
    n=~p
    pos=w@h[p].sum(0)
    neg=w@h[n].sum(0)
    correct=((margins>0)==truth)
    tp=w@(correct[:,p]@h[p]).T
    tn=w@(correct[:,n]@h[n]).T
    wrong=(pos+neg)[:,None]-tp-tn
    f1=tp/(2*tp+wrong)+tn/(2*tn+wrong)
    pair=.5+.5*np.sign(margins[:,p,None]-margins[:,None,n])
    counts=h[p].T@pair@h[n]
    wins=np.stack([np.einsum("ij,ij->i",w@matrix,w) for matrix in counts],axis=1)
    auc=wins/(pos*neg)[:,None]
    values=[f1,auc]
    if fields!=FIELDS:
        assert fields==("f1","auc","acc","nll")
        total=(pos+neg)[:,None]
        losses=np.logaddexp(0,margins*(1-2*truth))
        values.extend(((tp+tn)/total,(w@(losses@h).T)/total))
    est=np.stack(values,axis=2)
    ref=metrics(truth,margins)
    np.testing.assert_allclose(est[0],np.stack([ref[k] for k in fields],axis=1),rtol=0,atol=2e-12)
    return est


def rotation(root,s,f,seed,arm):
    tag="matched"+str(11231+(seed-SEEDS[0])%3) if arm=="matched" else arm
    return [get(root,STAGES.get(arm,"mechanism"),s,f,seed,tag,30)]


def fixed(root,schemes,seeds,contrasts,name,fetch=rotation,fields=FIELDS):
    rng=np.random.default_rng(7121222)
    d,_=read_corrected()
    labels=d.label.to_numpy()
    groups=np.unique(d.group,return_inverse=True)[1].ravel()
    k=d.group.nunique()
    weights=np.vstack([np.ones((1,k)),rng.exponential(size=(DRAWS,k))])
    def counts(n):
        draws=rng.multinomial(n,np.ones(n)/n,size=DRAWS)
        return np.vstack([np.ones((1,n)),draws])/n
    seed_weights=counts(len(seeds))
    scheme_weights=counts(len(schemes))
    conditions=sorted(set(arm for pair in contrasts for arm in pair))
    by_scheme=[]
    for j,s in enumerate(schemes):
        data=np.zeros((len(conditions),len(weights),len(fields)))
        for f in range(4):
            va=None
            anchors=[]
            for k,arm in enumerate(conditions):
                margins=[]
                for seed in seeds:
                    views=[]
                    for ids,m in fetch(root,s,f,seed,arm):
                        if va is None:
                            va=ids
                        assert np.array_equal(va,ids)
                        views.append(m)
                    margins.append(views)
                y,g=labels[va],groups[va]
                # Score every fit separately. Average maps within a seed only after scoring.
                mat=np.stack(margins).reshape(-1,len(va))
                result=weighted(y,g,mat,weights,fields).reshape(len(weights),len(seeds),-1,len(fields)).mean(2)
                data[k]+=np.einsum("ij,ijk->ik",seed_weights,result)/4
                if k<2:
                    anchors.append((mat.reshape(len(seeds),-1,len(va)),result[:11]))
            # Cross-check pooled and individual-seed estimates using independent formulas.
            left,right=anchors
            ma,mb=np.broadcast_arrays(left[0],right[0])
            same,_=evaluate_pair(y,g,ma.reshape(-1,len(va)),mb.reshape(-1,len(va)),weights[:11])
            np.testing.assert_allclose(same[:,:len(fields)],(left[1]-right[1]).mean(1),atol=2e-12,rtol=0)
            for ix in (0,len(seeds)-1):
                one,_=evaluate_pair(y,g,ma[ix],mb[ix],weights[:11])
                np.testing.assert_allclose(one[:,:len(fields)],left[1][:,ix]-right[1][:,ix],atol=2e-12,rtol=0)
        by_scheme.append(np.stack([data[conditions.index(a)]-data[conditions.index(b)] for a,b in contrasts]))
        print(name,s,"validated",flush=True)
    by_scheme=np.stack(by_scheme)
    rows=[]
    for rule,x in (("groups_seeds",by_scheme.mean(0)),
                   ("groups_seeds_schemes",np.einsum("sbik,is->bik",by_scheme,scheme_weights))):
        points=x[:,0,:]
        draws=x[:,1:,:]
        sd=draws.std(1,ddof=1)
        assert np.isfinite(x).all() and (sd>0).all()
        maxima=np.max(abs(draws-points[:,None,:])/sd[:,None,:],axis=(0,2))
        quantile=np.quantile(maxima,.95)
        for i,(a,b) in enumerate(contrasts):
            for j,field in enumerate(fields):
                target=points[i,j]
                delta=quantile*sd[i,j]
                low,high=np.quantile(draws[i,:,j],[.025,.975])
                rows.append(dict(contrast=a+"-"+b,metric=field,rule=rule,estimate=target,
                    low=low,high=high,simultaneous_low=target-delta,simultaneous_high=target+delta,
                    sd=sd[i,j],draws=DRAWS,simultaneous_size=len(contrasts)*len(fields)))
    frame=pd.DataFrame(rows)
    frame.to_csv(root/f"joint_{name}.csv",index=False)
    print(frame[["contrast","metric","rule","estimate","low","high","simultaneous_low","simultaneous_high"]].round(5).to_string(index=False))


def subsets():
    rows=[]
    for root,schemes in ((RESULTS,"A"),(RESULTS,"ABCDE"),(OUT,SCHEMES)):
        q=pd.read_csv(root/"pairs_primary.csv.gz")
        q=q[(q.contrast=="kd-ce_30")&q.scheme.isin(list(schemes))]
        a=q.groupby("seed")[list(FIELDS)].mean()
        assert tuple(a.index)==SEEDS
        for seeds in combinations(SEEDS,3):
            rows.append(dict(schemes=schemes,seeds=" ".join(map(str,seeds)),**a.loc[list(seeds)].mean().to_dict()))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/"seed_triples.csv",index=False)
    print(table.groupby("schemes")[list(FIELDS)].agg(["min","median","max"]).round(5))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["primary","controls"])
    with threadpool_limits(limits=1):
        if parser.parse_args().stage=="primary":
            subsets()
            fixed(OUT,SCHEMES,SEEDS,(("kd","ce"),),"primary")
        else:
            fixed(OUT,SCHEMES,SEEDS[:6],PAIRS,"controls")
