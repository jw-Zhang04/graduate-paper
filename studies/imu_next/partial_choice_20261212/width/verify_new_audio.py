"""Check the new sample against the private source lists and explain any missed 168-frame joins."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from group_eval import summarize,NEW_LAYOUT,group_rows,PRIVATE
from cohort import members,MFCC
from choose_width import write


def run(cache):
    folder=cache/PRIVATE
    dest=folder/"group_holdout"
    selected=pd.read_csv(dest/"members.csv")
    first=pd.read_csv(cache/"selected.csv")
    used=pd.concat([pd.read_csv(p,usecols=["uid","timestamp"]) for p in
        [cache/"attoumi_sample.csv",folder/"candidates.csv",folder/"prospective"/"members.csv",
         folder/"transfer"/"candidates.csv"]])
    rng=np.random.default_rng(121215)
    with ZipFile(cache/"features.zip") as archive:
        files=members(archive)
        for person,uid in enumerate(sorted(files),1):
            d=pd.read_csv(archive.open(files[uid]),usecols=["timestamp",MFCC],compression="gzip")
            old=set(used[used.uid==uid].timestamp)
            old.update(d.iloc[first[first.person_order==person].feature_row].timestamp)
            ref=np.array(sorted(old))
            ts=np.sort(d.dropna().timestamp.to_numpy())
            lo=np.searchsorted(ref,ts-599)
            hi=np.searchsorted(ref,ts+599,side="right")
            clear=ts[lo==hi]
            kept=[]
            j=0
            while j<len(clear):
                kept.append(clear[j])
                j=np.searchsorted(clear,clear[j]+600)
            chosen=np.sort(rng.choice(kept,min(10,len(kept)),replace=False))
            actual=selected[selected.uid==uid]
            np.testing.assert_array_equal(chosen,actual.timestamp)
            assert actual.person.eq(person).all()
            np.testing.assert_allclose(d.set_index("timestamp").loc[chosen,MFCC],actual.mean_mfcc0,atol=1e-12)
    with np.load(dest/"extract.npz") as z:
        ix=z["source"]
        frames=z["frames"]
    eligible=[]
    for i,row in selected.iterrows():
        x=pd.read_csv(dest/"raw"/f"{i:04}.dat",header=None).dropna(axis=1,how="all").to_numpy()
        assert x.shape[1]==13 and np.isfinite(x).all() and abs(x[:,0].mean()-row.mean_mfcc0)<1e-4
        if len(x)>=257:
            np.testing.assert_array_equal(x[:257],frames[len(eligible)])
            eligible.append(i)
    np.testing.assert_array_equal(eligible,ix)
    print("Independent time filter and sample match:",len(selected),"candidates",len(ix),"eligible")
    x=summarize(frames,168,NEW_LAYOUT[168])
    ids=group_rows(x).reshape(-1,3)
    hist=[pd.Series(col).value_counts().to_dict() for col in x[:,26:].T]
    detail=[]
    for n in np.flatnonzero(np.ptp(ids,axis=1)>0):
        for i,j in combinations(range(3),2):
            a,b=x[n*3+i,26:],x[n*3+j,26:]
            equal=a==b
            rare=equal&np.array([counts[value]<=3 for counts,value in zip(hist,a)])
            detail.append(dict(source_order=n,slot1=i,slot2=j,shared=168-(NEW_LAYOUT[168][j]-NEW_LAYOUT[168][i]),
                   same_channel=equal.reshape(2,13).any(axis=0).sum(),
                   retained=rare.reshape(2,13).any(axis=0).sum(),linked=int(ids[n,i]==ids[n,j])))
    if detail:
        write("group_missed",detail)
        print(pd.DataFrame(detail).to_string(index=False))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("cache",type=Path)
    run(p.parse_args().cache)
