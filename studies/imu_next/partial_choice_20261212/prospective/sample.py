"""Sample new MFCC-only recording IDs. Cache is separate from both classification cohorts."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from cohort import PRIVATE, MFCC, members, platform_map, session, directory, read_member


def select(cache, folder):
    platforms=platform_map(cache)
    first=pd.read_csv(cache/"selected.csv")
    old=pd.read_csv(cache/"attoumi_sample.csv")
    recent=pd.read_csv(cache/PRIVATE/"candidates.csv")
    assert len(old)==1036 and len(first)==61 and len(recent)==1232
    exclude=pd.concat([old[["uid","timestamp"]],recent[["uid","timestamp"]]])
    rng=np.random.default_rng(121201)
    selected=[]
    with ZipFile(cache/"features.zip") as archive:
        files=members(archive)
        for person,uid in enumerate(sorted(files),1):
            d=pd.read_csv(archive.open(files[uid]),compression="gzip",usecols=["timestamp",MFCC])
            fixed=first.loc[first.person_order==person,"feature_row"]
            past=np.unique(np.r_[d.loc[fixed,"timestamp"],exclude.loc[exclude.uid==uid,"timestamp"]])
            times=d.loc[d[MFCC].notna(),"timestamp"].sort_values().to_numpy()
            clear=np.ones(len(times),bool)
            for t in past:
                clear &= np.abs(times-t)>=600
            chain=[]
            for t in times[clear]:
                if not chain or t-chain[-1]>=600:
                    chain.append(t)
            if not chain:
                continue
            keep=np.sort(rng.choice(chain,min(len(chain),12),replace=False))
            centers=d.set_index("timestamp").loc[keep,MFCC].to_numpy()
            for t,avg in zip(keep,centers):
                selected.append((person,platforms[uid],uid,int(t),avg,len(chain),np.abs(past-t).min()))
    table=pd.DataFrame(selected,columns=["person","platform","uid","timestamp","mean_mfcc0","chain","gap"])
    assert table.gap.min()>=600 and table.groupby("person").timestamp.diff().min()>=600
    assert not table.duplicated(["person","timestamp"]).any()
    path=folder/"members.csv"
    if path.exists():
        pd.testing.assert_frame_equal(table,pd.read_csv(path))
    else:
        table.to_csv(path,index=False)
    print("MFCC records selected",len(table),"participants",table.person.nunique(),
          "minimum previous gap",table.gap.min(),flush=True)


def fetch(cache,folder):
    table=pd.read_csv(folder/"members.csv")
    with session() as s:
        index=directory(s,cache,"audio")
    rows=list(table.itertuples())
    assert all((r.uid,r.timestamp) in index for r in rows)
    raw=folder/"raw"
    raw.mkdir(exist_ok=True)
    worker=local()
    def download(r):
        item=index[r.uid,r.timestamp]
        path=raw/f"{r.Index:04}.dat"
        if path.exists() and path.stat().st_size==item.file_size:
            return 0
        if not hasattr(worker,"session"):
            worker.session=session()
        result=read_member(worker.session,"audio",item)
        partial=path.with_suffix(".partial")
        partial.write_bytes(result)
        partial.replace(path)
        return len(result)
    total=download(rows[0])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(1,len(rows),60):
            chunk=rows[start:start+60]
            total+=sum(pool.map(download,chunk))
            print("Ready",start+len(chunk),"/",len(rows),"new bytes",total,flush=True)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("cache",type=Path)
    ap.add_argument("stage",choices=("select","fetch"))
    args=ap.parse_args()
    out=args.cache/PRIVATE/"prospective"
    out.mkdir(parents=True,exist_ok=True)
    (select if args.stage=="select" else fetch)(args.cache,out)
