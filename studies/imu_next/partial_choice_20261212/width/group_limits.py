"""Assess group-size warnings and the sensitivity to table boundaries and four-window layouts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from group_eval import batches,MODES
from group_rows import group_rows
from train_width import PRIVATE,HERE
from choose_width import write


def diagnose(a,k=3,mode="bounded"):
    ids=group_rows(a,k,mode)
    count=np.bincount(ids)
    assert len(a)%k==0
    n=len(a)//k
    cells=ids.reshape(n,k)
    observed=np.unique(np.column_stack((ids,np.repeat(np.arange(n),k))),axis=0)
    origins=np.bincount(observed[:,0])
    mixed=(origins[cells]>1).any(axis=1)
    fractured=np.ptp(cells,axis=1)>0
    wrong=mixed|fractured
    size_error=(count[cells]!=k).any(axis=1)
    assert not (size_error&~wrong).any()
    tp=sum(int((cells[:,i]==cells[:,j]).sum()) for i in range(k) for j in range(i))
    return dict(records=n,complete=int((~wrong).sum()),split=int(fractured.sum()),merged=int(mixed.sum()),
               flagged_records=size_error.sum(),unflagged_errors=(wrong&~size_error).sum(),
               mixed_full_components=((count==k)&(origins>1)).sum(),groups=len(count),
               undersized=(count<k).sum(),oversized=(count>k).sum(),largest=count.max(),
               tp=tp,fp=int(np.sum(count*(count-1)//2))-tp,fn=n*k*(k-1)//2-tp)


def tables(cache,stage):
    source=cache/PRIVATE
    warnings=[]
    for part,width,precision,x in batches(source,stage):
        row=diagnose(x)
        warnings.append(dict(sample=part,width=width,format=precision,**row))
    check=pd.read_csv(HERE/f"group_{stage}.csv").query("rule=='bounded'")
    for col in ("records","complete","split","merged","tp","fp","fn"):
        np.testing.assert_array_equal(check[col],pd.DataFrame(warnings)[col])
    write("group_size_"+stage,warnings)
    print(pd.DataFrame(warnings).query("width==168").to_string(index=False))


def subsets(folder):
    with np.load(folder/"width"/"dev.npz") as z:
        x=z["audio"][1]
        assert z["lengths"][1]==168
    rows=[]
    for s in range(4101,4141):
        groups=np.random.default_rng(s).permutation(582).reshape(3,194)
        for i,subset in enumerate(groups):
            rows.append(dict(seed=s,chunk=i,**diagnose(x[subset].reshape(-1,52))))
    write("group_chunks",rows)
    total=pd.DataFrame(rows).groupby("seed")[["complete","merged","split","unflagged_errors","fp","fn"]].sum()
    print(total.agg(["min","mean","max"]).to_string())
    print("partitions with any errors",int((total.complete!=582).sum()))


def old(cache):
    src=pd.read_csv(cache/"attoumi_sample.csv")
    assert len(src)==1036
    signals=[]
    for sample in src.itertuples():
        name=f"{sample.person:02}_{int(sample.timestamp)}_audio.dat"
        x=pd.read_csv(cache/"attoumi_raw"/name,header=None).dropna(axis=1,how="all").to_numpy()
        if len(x)>=344 and x.shape[1]==13 and np.isfinite(x).all():
            signals.append(x[:344])
    raw=np.stack(signals)
    rows=[]
    natural=[0,87,173,260]
    for w,positions in [(84,natural),(168,[0,45,131,176]),(344,[0]*4)]:
        values=[]
        for start,base in zip(positions,natural):
            assert 0<=start<=base and base+84<=start+w<=344
            x=raw[:,start:start+w]
            values.append(np.column_stack([f(x,axis=1) for f in (np.mean,np.std,np.min,np.max)]))
        a=np.stack(values,axis=1).reshape(-1,52).astype(np.float32)
        for mode in MODES:
            fields=diagnose(a,4,mode)
            ids=group_rows(a,4,mode)
            perm=np.random.default_rng(121216).permutation(len(a))
            b=group_rows(a[perm],4,mode)[np.argsort(perm)]
            assert len(set(zip(ids,b)))==len(np.unique(ids))==len(np.unique(b))
            rows.append(dict(sample="history",width=w,mode=mode,candidates=len(src),**fields))
    write("group_four",rows)
    print(pd.DataFrame(rows)[["width","mode","records","complete","split","merged","largest","unflagged_errors","fp","fn"]].to_string(index=False))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("stage",choices=("existing","holdout"))
    args=p.parse_args()
    tables(args.cache,args.stage)
    if args.stage=="existing":
        subsets(args.cache/PRIVATE)
        old(args.cache)
