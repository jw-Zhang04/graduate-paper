"""Final audio-only sample for evaluating reconstruction of recording groups."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from cohort import PRIVATE,MFCC,members,platform_map
from prospective.sample import fetch


def select(cache,folder):
    source=cache/PRIVATE
    first=pd.read_csv(cache/"selected.csv")
    history=[cache/"attoumi_sample.csv",source/"candidates.csv",source/"prospective"/"members.csv",
             source/"transfer"/"candidates.csv"]
    used=[pd.read_csv(file,usecols=["uid","timestamp"]) for file in history]
    assert len(first)==61 and [len(k) for k in used]==[1036,1232,720,484]
    prior=pd.concat(used)
    plat=platform_map(cache)
    rng=np.random.default_rng(121215)
    results=[]
    support=[]
    with ZipFile(cache/"features.zip") as archive:
        files=members(archive)
        for person,uid in enumerate(sorted(files),1):
            table=pd.read_csv(archive.open(files[uid]),compression="gzip",usecols=["timestamp",MFCC])
            ids=first.loc[first.person_order==person,"feature_row"]
            old=np.unique(np.r_[table.loc[ids,"timestamp"],prior.loc[prior.uid==uid,"timestamp"]])
            times=table.loc[table[MFCC].notna(),"timestamp"].sort_values().to_numpy()
            gaps=np.min(np.abs(times[:,None]-old),axis=1)
            feasible=times[gaps>=600]
            chain=[]
            for t in feasible:
                if not chain or t-chain[-1]>=600:
                    chain.append(t)
            chosen=np.sort(rng.choice(chain,min(10,len(chain)),replace=False))
            summary=table.set_index("timestamp").loc[chosen,MFCC].to_numpy()
            for t,x in zip(chosen,summary):
                results.append((person,plat[uid],uid,int(t),x,np.min(np.abs(old-t))))
            support.append(dict(person=person,platform=plat[uid],available=len(times),after_gap=len(feasible),
                                spaced=len(chain),selected=len(chosen)))
    result=pd.DataFrame(results,columns=["person","platform","uid","timestamp","mean_mfcc0","gap"])
    assert result.gap.min()>=600 and result.groupby("person").timestamp.diff().min()>=600
    assert not result.duplicated(["uid","timestamp"]).any()
    output=folder/"members.csv"
    if output.exists():
        pd.testing.assert_frame_equal(pd.read_csv(output),result)
    else:
        result.to_csv(output,index=False)
    pd.DataFrame(support).to_csv(HERE/"group_sampling.csv",index=False)
    print("Selected",len(result),"from",result.person.nunique(),"people, minimum prior gap",result.gap.min())


def clean(folder):
    records=pd.read_csv(folder/"members.csv")
    data=[]
    rows=[]
    for i,r in records.iterrows():
        fn=folder/"raw"/f"{i:04}.dat"
        x=pd.read_csv(fn,header=None).dropna(axis=1,how="all").to_numpy()
        err=np.nan
        if x.shape[1]!=13 or not np.isfinite(x).all():
            qc="shape_or_value"
        else:
            err=abs(x[:,0].mean()-r.mean_mfcc0)
            qc="mean" if err>=1e-4 else "short" if len(x)<257 else "ok"
        rows.append(dict(person=r.person,platform=r.platform,qc=qc,error=err))
        if qc=="ok":
            data.append(x[:257])
    frame=pd.DataFrame(rows)
    flow=frame.groupby(["platform","qc"],as_index=False).agg(
        people=("person","nunique"),records=("qc","size"),max_error=("error","max"))
    flow.to_csv(HERE/"group_quality.csv",index=False)
    print(flow.to_string(index=False))
    use=frame[frame.qc=="ok"]
    np.savez_compressed(folder/"extract.npz",frames=np.stack(data),person=use.person.to_numpy(),
                        source=use.index.to_numpy())
    print("Usable",len(use),use.person.nunique(),"people")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("stage",choices=("select","fetch","extract"))
    args=parser.parse_args()
    dest=args.cache/PRIVATE/"group_holdout"
    dest.mkdir(exist_ok=True)
    if args.stage=="select":
        select(args.cache,dest)
    elif args.stage=="fetch":
        fetch(args.cache,dest)
    else:
        clean(dest)
