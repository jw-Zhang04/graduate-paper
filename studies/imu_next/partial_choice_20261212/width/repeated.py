"""Test a feature-only overlap screen when the training side contains two windows per source."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from train_width import WIDTHS, PRIVATE, meta, tables
from audit_extrema import audit
from choose_width import write
from screen_width import row_key


def equal_column(r,q):
    # Return all (query, reference) pairs with equal values in this one column.
    order=np.argsort(r)
    lo,hi=np.searchsorted(r[order],q),np.searchsorted(r[order],q,side="right")
    count=hi-lo
    i=np.repeat(np.arange(len(q)),count)
    loc=np.arange(len(i))-np.repeat(np.cumsum(count)-count,count)+lo[i]
    return i,order[loc],count


def candidates(reference,query):
    """Compute pair membership without using provenance. Input is mean/std/min/max x 13."""
    r,q=reference,query
    size=(len(q),len(r))
    exact=np.zeros(size,bool)
    i,j,_=equal_column(row_key(r),row_key(q))
    exact[i,j]=True
    hits=np.zeros((3,len(q)*len(r)),np.uint8)
    for channel in range(13):
        pairs=[[],[],[]]
        for k in [26+channel,39+channel]:
            i,j,n=equal_column(r[:,k],q[:,k])
            m=np.bincount(j,minlength=len(r))
            # Two training occurrences may legitimately correspond to one validation occurrence.
            ij=i*len(r)+j
            for part,values in zip(pairs,(ij,ij[n[i]==1],ij[m[j]==1])):
                part.append(values)
        for vote,pair in zip(hits,pairs):
            vote[np.union1d(*pair)]+=1
    unfiltered,filtered,reverse=(hits.reshape(3,*size)>=2)
    for direct,ref,check,drop in ((unfiltered,r,q,False),(filtered,r,q,True),(reverse.T,q,r,True)):
        expected=audit(ref[:,26:],check[:,26:],drop)
        np.testing.assert_array_equal(direct.sum(axis=1),expected.candidates)
    assert (filtered<=unfiltered).all() and (reverse<=unfiltered).all()
    return {"exact":exact,"unfiltered":unfiltered,"filtered":filtered,
            "exact_or_filtered":exact|filtered,"either_direction_or_exact":filtered|reverse|exact}


def report(data,width,slot,offsets):
    ndev,noriginal,ntotal=offsets
    groups=np.repeat(np.arange(ntotal),3)
    slots=np.arange(len(groups))%3
    if slot==-1:
        train=groups<ndev
        query=~train
    else:
        train=(groups<ndev)&(slots!=slot)
        query=slots==slot
    assert not (train&query).any()
    assert (train.sum(),query.sum())==((1746,2772) if slot==-1 else (1164,1506))
    matches=candidates(data[train],data[query])
    gid,rid=groups[query],groups[train]
    same=gid[:,None]==rid[None,:]
    actual=same&(width>84)
    assert np.array_equal(matches["exact"],same&(width==257))
    for part,use in (("dev",gid<ndev),("original",(gid>=ndev)&(gid<ndev+noriginal)),
                     ("additional",gid>=ndev+noriginal)):
        if not use.any():
            continue
        truth=actual[use]
        for rule,res in matches.items():
            mark=res[use]
            alarm=mark.any(axis=1)
            correct=(mark&truth).any(axis=1)
            other=(mark&~same[use]).any(axis=1)
            count=truth.any(axis=1)
            yield dict(width=width,slot=slot,part=part,rule=rule,queries=len(alarm),
                       shared=count.sum(),flagged=alarm.sum(),located=correct.sum(),
                       missed=(count&~correct).sum(),wrong_source=other.sum(),
                       false_alarm=(alarm&~count).sum(),ambiguous=(correct&other).sum(),
                       single_true_row=(correct&(mark.sum(axis=1)==1)).sum())


def main(cache):
    old,new,use,_=tables()
    parts=[]
    for name,t in (("dev",meta("dev")),("locked",old),("transfer",new)):
        with np.load(cache/PRIVATE/"width"/(name+".npz")) as z:
            np.testing.assert_array_equal(z["record"],t.record)
            np.testing.assert_array_equal(z["lengths"],WIDTHS)
            part=z["audio"]
            parts.append(part[:,use] if name=="transfer" else part)
    x=np.concatenate(parts,axis=1)
    assert x.shape==(3,1506,3,52) and x.dtype==np.float32 and np.isfinite(x).all()
    rows=[]
    for h,width in enumerate(WIDTHS):
        for slot in (0,1,2,-1):
            rows.extend(report(x[h].reshape(-1,52),width,slot,(582,512,1506)))
    frame=pd.DataFrame(rows)
    assert len(frame)==165
    write("repeated",rows)
    frame["partition"]=np.where(frame.slot<0,"final",np.where(frame.part=="dev","same","other"))
    fields=["queries","shared","flagged","located","missed","wrong_source","false_alarm","ambiguous","single_true_row"]
    tab=frame.groupby(["width","partition","rule"],sort=False)[fields].sum().reset_index()
    write("repeated_summary",tab.to_dict("records"))
    print(tab[["width","partition","rule","flagged","located","wrong_source","false_alarm"]].to_string(index=False))


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("cache",type=Path)
    with threadpool_limits(limits=1):
        main(ap.parse_args().cache)
