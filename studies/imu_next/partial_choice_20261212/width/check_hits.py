"""Replay the full-cohort checklist by explicit comparisons. Inspect every unmatched flag."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from train_width import HERE,ROOT,WIDTHS,PRIVATE,meta
from choose_width import write

STARTS=((0,87,173),(0,45,89),(0,0,0))


def compare(train,queries):
    # Independent implementation. Every eligible match contributes once per channel.
    x=train[:,26:]
    q=queries[:,26:]
    once=np.empty_like(x,dtype=bool)
    for c in range(x.shape[1]):
        _,ix,freq=np.unique(x[:,c],return_inverse=True,return_counts=True)
        once[:,c]=freq[ix]==1
    result=[]
    for z in q:
        both=(x==z)&once
        votes=both[:,:13]|both[:,13:]
        total=np.count_nonzero(votes,axis=1)
        maximum=total.max()
        ids=np.flatnonzero(total==maximum)
        row=int(ids[0]) if maximum>=2 and len(ids)==1 else -1
        pairs=np.flatnonzero(both[row]) if row!=-1 else []
        result.append((maximum>=2,row,int(maximum),pairs))
    return result


def run(cache):
    d=meta("dev")
    raw=cache/PRIVATE
    m=pd.read_csv(raw/"manifest.csv").query("part=='dev'").reset_index(drop=True)
    np.testing.assert_array_equal(d.record,m.record)
    index=pd.Series(d.index,index=d.record)
    roles=pd.read_csv(ROOT/"roles.csv")
    original=pd.read_csv(HERE/"screen.csv").query("panel==-1 and screen=='extrema'").set_index("width")
    with np.load(raw/"width"/"dev.npz") as z:
        x=z["audio"]
        np.testing.assert_array_equal(z["lengths"],WIDTHS)
        np.testing.assert_array_equal(z["record"],d.record)
    frames={}
    def segment(i,h,slot):
        if i not in frames:
            rec=m.iloc[i]
            path=raw/"raw"/f"{rec.person:02}_{int(rec.timestamp)}_audio.dat"
            frames[i]=pd.read_csv(path,header=None).dropna(axis=1,how="all").to_numpy().astype(np.float32)
        start=STARTS[h][slot]
        return frames[i][start:start+WIDTHS[h]],start
    rows=[]
    error=[]
    for h,width in enumerate(WIDTHS):
        counts=defaultdict(int)
        hit_sets=defaultdict(set)
        for (turn,r),block in roles.groupby(["direction","round"]):
            a,b,c=[index.loc[block[col]].to_numpy() for col in ("A","B","C")]
            tr=np.stack([3*a+1,3*c,3*c+1,3*c+2],axis=1).ravel()
            table=x[h].reshape(-1,52)[tr]
            for side,ids in enumerate((a,b)):
                slots=np.stack([3*ids,3*ids+2],axis=1).ravel()
                tests=x[h].reshape(-1,52)[slots]
                votes=compare(table,tests)
                counts[f"n{side}"]+=len(ids)*2
                for pos,(flag,row,maximum,pairs) in enumerate(votes):
                    if not flag:
                        continue
                    counts[f"flags{side}"]+=1
                    i,j=divmod(int(slots[pos]),3)
                    hit_sets[side].add((i,j))
                    if side==0 and width!=84 and row!=-1 and tr[row]==i*3+1:
                        counts["located"]+=1
                        continue
                    assert row!=-1
                    u,v=divmod(int(tr[row]),3)
                    q,s0=segment(i,h,j)
                    t,s1=segment(u,h,v)
                    assert len(pairs)>0
                    detail=[]
                    for k in pairs:
                        pos_fn=np.argmin if k<13 else np.argmax
                        k1=k%13
                        qa=int(pos_fn(q[:,k1]))
                        ta=int(pos_fn(t[:,k1]))
                        assert q[qa,k1]==t[ta,k1]
                        detail.append((k1,"min" if k<13 else "max",s0+qa,s1+ta))
                    error.append(dict(width=width,direction=turn,rotation=r,side="AB"[side],
                                      query_record=d.record.iloc[i],query_slot=j,
                                      reference_record=d.record.iloc[u],reference_slot=v,
                                      same_person=int(d.person.iloc[i]==d.person.iloc[u]),
                                      query_platform=d.platform.iloc[i],reference_platform=d.platform.iloc[u],
                                      votes=maximum,channels=" ".join(f"{c}_{stat}" for c,stat,_,_ in detail),
                                      query_frames=" ".join(str(q) for _,_,q,_ in detail),
                                      reference_frames=" ".join(str(k) for _,_,_,k in detail),
                                      equal_first_frame=int(np.array_equal(q[0],t[0]))))
        ref=original.loc[width]
        assert counts["flags0"]==ref.excluded_A and counts["flags1"]==ref.excluded_B
        assert counts["located"]==ref.located_A
        rows.append(dict(width=width,flags_A=counts["flags0"],flags_B=counts["flags1"],
                         n_A=counts["n0"],n_B=counts["n1"],located=counts["located"],
                         distinct_A=len(hit_sets[0]),distinct_B=len(hit_sets[1])))
    write("hit_checks",rows)
    write("false_flags",error)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(error).to_string(index=False))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("cache",type=Path)
    run(p.parse_args().cache)
