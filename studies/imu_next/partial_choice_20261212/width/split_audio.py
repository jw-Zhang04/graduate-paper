"""Paired row and group splits in the separate audio collection. No classification."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_pairs import RULES, candidate_sets
from prepare_width import LENGTHS, STARTS
from repeated import candidates
from train_width import PRIVATE
from choose_width import write

FIELDS=["queries","overlap","flag","located","wrong","missed","false_positive","unique_record","unique_row"]
SEEDS=range(3101,3141)


def extract(folder):
    sample=folder/"prospective"
    table=pd.read_csv(sample/"quality.csv")
    t=table[table.used==1]
    assert len(t)==666 and t.person.nunique()==60 and t.quality.eq("ok").all()
    keys=set(zip(t.person,t.timestamp))
    assert len(keys)==len(t)
    for old in (folder/"manifest.csv",folder/"transfer"/"qc.csv"):
        prior=pd.read_csv(old,usecols=["person","timestamp"])
        assert keys.isdisjoint(zip(prior.person,prior.timestamp))
    pieces=[]
    for i,row in t.iterrows():
        path=sample/"raw"/f"{i:04}.dat"
        x=pd.read_csv(path,header=None).dropna(axis=1,how="all").to_numpy()
        assert x.shape[1]==13 and len(x)>=257 and np.isfinite(x).all()
        assert abs(x[:,0].mean()-row.mean_mfcc0)<1e-4
        pieces.append(x[:257])
    raw=np.stack(pieces)
    ans=np.empty((3,666,3,52),np.float32)
    for k,(length,starts) in enumerate(zip(LENGTHS,STARTS)):
        for j,offset in enumerate(starts):
            block=raw[:,offset:offset+length,:]
            ans[k,:,j]=np.column_stack([fn(block,axis=1) for fn in (np.mean,np.std,np.min,np.max)])
    return ans.reshape(3,-1,52),np.repeat(t.person.to_numpy(),3)


def trial(data,seed,mode):
    rng=np.random.default_rng(seed)
    if mode=="row":
        perm=rng.permutation(1998)
    else:
        perm=(3*rng.permutation(666)[:,None]+np.arange(3)).ravel()
    tr,te=perm[:1398],perm[1398:]
    np.testing.assert_array_equal(np.sort(perm),np.arange(1998))
    amounts=np.bincount(tr//3,minlength=666)[te//3]
    assert amounts.max()<=2 and (mode=="row" or amounts.max()==0)
    for width,audio in zip(LENGTHS,data):
        r,q=audio[tr],audio[te]
        check=None
        if seed in (3101,3140):
            check=list(candidates(r,q).values())
        outcome=np.zeros((len(RULES),len(te),len(FIELDS)),np.int32)
        for i,sets in enumerate(candidate_sets(r,q)):
            source=te[i]//3
            shared=width>84 and amounts[i]>0
            for j,hits in enumerate(sets):
                if check is not None:
                    assert hits==set(np.flatnonzero(check[j][i]))
                origins={tr[index]//3 for index in hits}
                right=shared and source in origins
                other=bool(origins-{source})
                outcome[j,i]=[1,shared,bool(hits),right,other,shared and not right,
                              bool(hits) and not shared,right and not other,
                              right and len(hits)==1]
        yield width,te,amounts,outcome


def main(cache):
    data,who=extract(cache/PRIVATE)
    rows=[]
    check_people=[]
    for seed in SEEDS:
        for mode in ("row","record"):
            for width,query,amounts,outcome in trial(data,seed,mode):
                for n in np.unique(amounts):
                    for rule,values in zip(RULES,outcome):
                        total=values[amounts==n].sum(axis=0)
                        rows.append(dict(mode=mode,seed=seed,width=width,reference_count=n,
                                         rule=rule,**dict(zip(FIELDS,total))))
                check_people.append(pd.DataFrame(outcome[-1],columns=FIELDS).assign(
                    mode=mode,seed=seed,width=width,person=who[query],window=query))
    by_seed=pd.DataFrame(rows)
    cols=["mode","width","rule"]
    g=by_seed.groupby(cols+["seed"])[FIELDS].sum().reset_index()
    assert g.queries.eq(600).all() and len(g)==2*3*5*40
    assert (g.overlap==g.located+g.missed).all()
    assert (g.unique_row<=g.unique_record).all() and (g.unique_record<=g.located).all()
    total=g.groupby(cols)[FIELDS].sum().reset_index()
    for k in ("missed","false_positive","wrong"):
        total=total.merge(g.groupby(cols)[k].agg(["min","max"]).add_prefix(k+"_").reset_index(),
                          on=cols,validate="one_to_one")
    audit=pd.concat(check_people,ignore_index=True)
    agg=audit.groupby(["mode","width","person"])[FIELDS].sum().reset_index()
    assert (agg.groupby(["mode","width"])[FIELDS].sum().sort_index()==
            total[total.rule==RULES[-1]].set_index(["mode","width"])[FIELDS].sort_index()).all().all()
    counts=audit.groupby(["mode","width","window"])[FIELDS].sum().reset_index()
    sizes=counts.groupby(["mode","width"])[FIELDS].agg(lambda x:(x>0).sum()).reset_index()
    write("splits_by_seed",by_seed)
    write("splits_total",total)
    write("splits_people",agg)
    write("splits_distinct",sizes)
    print(total[total.rule==RULES[-1]].to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("cache",type=Path)
    with threadpool_limits(limits=1):
        main(parser.parse_args().cache)
