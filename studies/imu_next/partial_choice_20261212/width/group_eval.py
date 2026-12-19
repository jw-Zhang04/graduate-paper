"""Reconstruct train/test grouping keys blinded to labels and raw source indices."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from group_rows import group_rows
from train_width import PRIVATE,WIDTHS,HERE
from choose_width import write
from split_audio import extract
from prepare_width import STARTS

MODES=("exact","unlimited","bounded")
NEW_LAYOUT={84:(0,87,173),126:(0,66,131),168:(0,45,89),257:(0,0,0)}


def choose_two(n):
    return int((n*(n-1)//2).sum())


def evaluate(table,mode):
    assert len(table)%3==0
    n=len(table)//3
    result=group_rows(table,3,mode)
    # Membership must survive a row permutation, including on a table of singletons.
    perm=np.random.default_rng(121216).permutation(len(table))
    other=group_rows(table[perm],3,mode)[np.argsort(perm)]
    assert len(set(zip(result,other)))==len(np.unique(result))==len(np.unique(other))
    size=np.bincount(result)
    by_source=result.reshape(-1,3)
    split=np.ptp(by_source,axis=1)>0
    merged=np.zeros(n,bool)
    correct_pairs=0
    for i,groups in enumerate(by_source):
        values,counts=np.unique(groups,return_counts=True)
        merged[i]=np.any(size[values]!=counts)
        correct_pairs+=choose_two(counts)
    predicted=choose_two(size)
    total=n*3
    exact=~split&~merged
    return result,dict(records=n,groups=len(size),max_group=size.max(),oversized=(size>3).sum(),
            singleton=(size==1).sum(),complete=int(exact.sum()),split=int(split.sum()),merged=int(merged.sum()),
            both=int((merged&split).sum()),truth_pairs=total,predicted_pairs=predicted,tp=correct_pairs,
            fp=predicted-correct_pairs,fn=total-correct_pairs,
            precision=(correct_pairs/predicted if predicted else np.nan),recall=correct_pairs/total)


def summarize(raw,width,starts):
    assert len(starts)==3 and raw.shape[1:]==(257,13)
    out=[]
    for offset,natural in zip(starts,STARTS[0]):
        assert 0<=offset<=natural and natural+84<=offset+width<=257
        x=raw[:,offset:offset+width]
        out.append(np.column_stack([fn(x,axis=1) for fn in (np.mean,np.std,np.min,np.max)]))
    return np.stack(out,axis=1).reshape(-1,52).astype(np.float32)


def batches(folder,stage):
    if stage=="holdout":
        with np.load(folder/"group_holdout"/"extract.npz") as z:
            raw=z["frames"]
            assert len(np.unique(z["source"]))==len(raw)
        for length,starts in NEW_LAYOUT.items():
            x=summarize(raw,length,starts)
            yield "holdout",length,"float32",x
            if length==168:
                yield "holdout",length,"rounded2",np.round(x.astype(np.float64),2).astype(np.float32)
    else:
        for name,count in (("dev",582),("locked",512),("transfer",419),("prospective",666)):
            if name=="prospective":
                x=extract(folder)[0]
            else:
                with np.load(folder/"width"/f"{name}.npz") as z:
                    np.testing.assert_array_equal(z["lengths"],WIDTHS)
                    x=z["audio"].reshape(3,-1,52)
            assert x.shape==(3,3*count,52)
            for length,table in zip(WIDTHS,x):
                yield name,length,"float32",table


def run(cache,stage):
    rows=[]
    inferred={}
    for name,width,precision,table in batches(cache/PRIVATE,stage):
        for mode in MODES:
            groups,row=evaluate(table,mode)
            rows.append(dict(sample=name,width=width,format=precision,rule=mode,**row))
            if mode=="bounded" and name=="dev":
                inferred[width]=groups
    write("group_"+stage,rows)
    if stage=="existing":
        write("group_dev_ids",pd.DataFrame(dict(row=np.arange(1746),**{
            "width_"+str(h):g for h,g in inferred.items()})))
    print(pd.DataFrame(rows).query("rule=='bounded'")[["sample","width","format","records","groups",
          "max_group","complete","split","merged","fp","fn"]].to_string(index=False))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("stage",choices=("existing","holdout"))
    args=p.parse_args()
    run(args.cache,args.stage)
