"""Trace false candidate pairs among distinct natural windows to their actual first MFCC frames."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from design import PRIVATE, meta, save
from extrema import matches


def run(cache):
    folder=cache/PRIVATE
    dev=meta("dev")
    with np.load(folder/"dev.npz") as file:
        np.testing.assert_array_equal(file["record"],dev.record)
        table=file["natural"].reshape(-1,52)
    candidates=pd.read_csv(folder/"candidates.csv")
    frames=[]
    for rec in dev.record:
        r=candidates.iloc[rec]
        path=folder/"raw"/f"{int(r.person):02}_{int(r.timestamp)}_audio.dat"
        x=np.loadtxt(path,delimiter=",",usecols=range(13))
        frames.extend([x[k:k+84] for k in (0,87,173)])
    raw=np.stack(frames)
    mins,maxs=raw.min(axis=1),raw.max(axis=1)
    np.testing.assert_array_equal(np.c_[mins,maxs].astype(np.float32),table[:,26:])
    first=raw[:,0]
    who=np.repeat(dev.person.to_numpy(),3)
    os=np.repeat(dev.platform.to_numpy(),3)
    positions=np.tile([0,1,2],len(dev))
    score=matches(table,table)
    i,j=np.where(np.triu(score>=2,k=1))
    identical=np.all(first[i]==first[j],axis=1)
    same_coordinate=((first[i]==mins[i])&(first[j]==mins[j])|(first[i]==maxs[i])&(first[j]==maxs[j]))
    supplied=((first[i]==first[j])&same_coordinate).sum(axis=1)
    summary=pd.DataFrame(dict(platform_a=os[i],platform_b=os[j],position_a=positions[i],
                              position_b=positions[j],same_person=(who[i]==who[j]),votes=score[i,j],
                              identical_first=identical,shared_first_votes=supplied))
    save(summary.groupby(list(summary.columns),as_index=False).size(),"diagnostics/extrema_errors.csv")
    seen=np.zeros(len(first),bool)
    seen[np.r_[i,j]]=True
    _,inverse,frequency=np.unique(first,axis=0,return_inverse=True,return_counts=True)
    overview=[]
    for platform in ("android","iphone"):
        for k in range(3):
            idx=(positions==k)&(os==platform)
            repeat=idx&(frequency[inverse]>1)
            affected=idx&seen
            overview.append(dict(platform=platform,position=k,windows=idx.sum(),people=len(set(who[idx])),
                                 repeated_first=repeat.sum(),repeated_people=len(set(who[repeat])),
                                 largest_frequency=frequency[inverse[idx]].max(),affected=affected.sum(),
                                 affected_people=len(set(who[affected]))))
    save(pd.DataFrame(overview),"diagnostics/extrema_repeats.csv")
    print("Flagged disjoint pairs",len(i),"same first frame",identical.sum(),
          "at least two common extrema on first frame",(supplied>=2).sum(),
          "all votes on first frame",(supplied==score[i,j]).sum())


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("cache",type=Path)
    run(ap.parse_args().cache)
