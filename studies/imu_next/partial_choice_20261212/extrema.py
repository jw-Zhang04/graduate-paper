"""Count distinct same-direction extrema shared with one training summary, without fitting."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from design import HERE, PRIVATE, LEVELS, layout, meta, plan, save
from screening import contrast

OUT = HERE/"diagnostics"
PRECISION = ("float32","dp4","dp3","dp2","dp1")


def matches(query, reference, rare=False, channels=13):
    """Rows contain means, standard deviations, minima then maxima in channel order."""
    assert query.shape[1] == reference.shape[1] == 4*channels
    a = np.ascontiguousarray(query[:,2*channels:].T)
    b = reference[:,2*channels:].T.copy(order="C")
    if rare:
        for col in b:
            _,inv,count = np.unique(col,return_counts=True,return_inverse=True)
            col[count[inv]>1] = np.nan
    shared = np.zeros((len(query),len(reference)),np.int8)
    for j in range(channels):
        shared += (a[j,:,None]==b[j]) | (a[j+channels,:,None]==b[j+channels])
    return shared


def sanity():
    base = np.tile(np.arange(52,dtype=np.float32),(1,1))
    rows = np.repeat(base+100,3,axis=0)
    rows[0,[26,39]] = base[0,[26,39]]
    rows[1,27] = base[0,27]
    rows[2,26] = base[0,39]
    np.testing.assert_array_equal(matches(base,rows),[[1,1,0]])
    rows[2, [27,41]] = base[0,[27,41]]
    np.testing.assert_array_equal(matches(base,rows),[[1,1,2]])
    np.testing.assert_array_equal(matches(base,rows,True),[[1,0,1]])


def precision(x,code):
    return x if code=="float32" else np.round(x.astype(float),int(code[-1]))


def arrange(dev,natural,shifts,prec,rare):
    rows = []
    people = dev.person.to_numpy()
    base = precision(natural,prec).reshape(-1,52)
    query = precision(shifts,prec)
    assignments = plan(dev)
    for d,r in np.ndindex(2,3):
        idx,a,b = layout(assignments[d,r])
        gallery = base[idx]
        all_person = people[idx//3]
        for side,records in zip("AB",(a,b)):
            who = np.repeat(people[records],2)
            own = 4*np.repeat(np.arange(len(a)),2)
            if side=="A":
                np.testing.assert_array_equal(idx[own],3*np.repeat(a,2)+1)
            else:
                assert not np.intersect1d(idx//3,b).size
            for j,h in enumerate(LEVELS):
                q = query[records,j].reshape(-1,52)
                matrix = matches(q,gallery,rare)
                exposed = side=="A" and h>0
                true = matrix[np.arange(len(q)),own].copy() if exposed else np.zeros(len(q),np.int8)
                if h==84 and side=="A" and not rare:
                    assert np.all(true==13)
                for scope in (("all","person") if prec=="float32" and not rare else ("all",)):
                    m = matrix if scope=="all" else np.where(who[:,None]==all_person,matrix,-1)
                    best = m.max(1)
                    unique = (m==best[:,None]).sum(1)==1
                    other = m.copy()
                    if exposed:
                        other[np.arange(len(q)),own]=-1
                    rival = other.max(1)
                    assert (np.maximum(true,rival)==best).all()
                    rows.append(pd.DataFrame(dict(precision=prec,scope=scope,direction=d,side=side,h=h,
                                                  person=who,record=np.repeat(records,2),
                                                  end=np.tile((0,1),len(records)),best=best,
                                                  own=true,rival=rival,unique=unique,
                                                  false_pairs=(other>=2).sum(axis=1))))
    return pd.concat(rows,ignore_index=True)


def summarize(data,dev,prefix):
    rows, people_rows, counts = [], [], []
    alerts = np.full((2,len(LEVELS),len(dev),2),-1,np.int8)
    for (prec,scope,side,h), frame in data.groupby(["precision","scope","side","h"],sort=False):
        assert len(frame)==4*len(dev)
        assert not frame.duplicated(["direction","record","end"]).any()
        x = frame.best.to_numpy()
        a = frame.own.to_numpy()
        b = frame.rival.to_numpy()
        single = frame.unique.to_numpy()
        main = prec=="float32" and scope=="all"
        if main and side=="A":
            alerts[frame.direction,LEVELS.index(h),frame.record,frame.end]=x>=2
        tag = dict(precision=prec,scope=scope,side=side,h=h)
        for channel in range(14):
            counts.append(dict(**tag,votes=channel,best=(x==channel).sum(),wrong_best=(b==channel).sum(),
                               source=(a==channel).sum() if side=="A" and h else np.nan))
        for limit in (1,2,3,4):
            identified = (a>=limit)&(a>b)
            wrong = (b>=limit)&(b>a)&single
            ties = (x>=limit)&~single
            assert np.array_equal(identified|ties|wrong,x>=limit)
            rows.append(dict(**tag,threshold=limit,queries=len(x),alerts=(x>=limit).sum(),
                             rate=100*(x>=limit).mean(),source_above=(a>=limit).sum(),
                             unique_correct=identified.sum(),wrong_candidate=(b>=limit).sum(),
                             unique_wrong=wrong.sum(),unresolved=ties.sum(),
                             false_pairs=frame.false_pairs.sum() if limit==2 else np.nan))
        if main:
            for pid,t in frame.groupby("person"):
                people_rows.append(dict(person=pid,side=side,h=h,queries=len(t),alerts=(t.best>=2).sum(),
                                        unique_correct=((t.own>=2)&(t.own>t.rival)).sum(),
                                        wrong_candidate=(t.rival>=2).sum()))
    assert alerts.min()>=0
    save(pd.DataFrame(rows),prefix+"summary.csv")
    save(pd.DataFrame(people_rows),prefix+"people.csv")
    save(pd.DataFrame(counts),prefix+"counts.csv")
    return alerts.astype(bool)


def natural_pairs(natural):
    rows=[]
    for prec in PRECISION:
        raw=precision(natural,prec).reshape(-1,52)
        matrix=matches(raw,raw)
        np.fill_diagonal(matrix,-1)
        assert np.array_equal(matrix,matrix.T)
        for lim in (1,2,3,4):
            hit=matrix>=lim
            rows.append(dict(precision=prec,threshold=lim,blocks=len(raw),
                             pairs=len(raw)*(len(raw)-1)//2,flagged_pairs=hit.sum()//2,
                             affected=hit.any(axis=1).sum(),max_votes=matrix.max()))
    save(pd.DataFrame(rows),"diagnostics/extrema_natural.csv")


def main(cache,rare):
    sanity()
    dev=meta("dev")
    with np.load(cache/PRIVATE/"dev.npz") as z:
        np.testing.assert_array_equal(dev.record,z["record"])
        natural,shifts=z["natural"],z["shifts"]
    assert natural.dtype==shifts.dtype==np.float32
    prefix="diagnostics/extrema_unique_" if rare else "diagnostics/extrema_"
    if not rare:
        natural_pairs(natural)
    table=pd.concat([arrange(dev,natural,shifts,v,rare) for v in PRECISION],ignore_index=True)
    flags=summarize(table,dev,prefix)
    if rare:
        with np.load(OUT/"extrema_flags.npz") as ref:
            assert not np.any(flags & ~ref["flags"])
    with np.load(HERE/"predictions"/"roles_-1.npz") as z:
        p=z["pred"][:,0]
    rows = [dict(h=h,**contrast(dev,p,~flags[:,j],j)) for j,h in enumerate(LEVELS) if j]
    save(pd.DataFrame(rows),prefix+"remaining.csv")
    np.savez_compressed(HERE/(prefix+"flags.npz"),flags=flags,views=LEVELS)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("cache",type=Path)
    ap.add_argument("--unique",action="store_true")
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        main(args.cache,args.unique)
