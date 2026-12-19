"""Descriptive participant concentration of source recovery in the final unlabeled audio sample."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from group_eval import batches,group_rows,PRIVATE,HERE,write


def run(cache):
    folder=cache/PRIVATE
    dest=folder/"group_holdout"
    table=pd.read_csv(dest/"members.csv")
    with np.load(dest/"extract.npz") as z:
        used=table.iloc[z["source"]].reset_index(drop=True)
        np.testing.assert_array_equal(used.person,z["person"])
    ref=pd.read_csv(HERE/"group_holdout.csv").query("rule=='bounded'").set_index(["width","format"])
    rows=[]
    for part,width,precision,x in batches(folder,"holdout"):
        inferred=group_rows(x).reshape(-1,3)
        assert len(inferred)==len(used)
        size=np.bincount(inferred.ravel())
        split=(np.ptp(inferred,axis=1)>0)
        ok=(~split)&(size[inferred[:,0]]==3)
        merged=np.array([any(size[g]>np.count_nonzero(ids==g) for g in set(ids)) for ids in inferred])
        assert np.array_equal(ok,~(split|merged))
        assert int(ok.sum())==ref.loc[(width,precision),"complete"]
        for (person,device),indices in used.groupby(["person","platform"]).groups.items():
            rows.append(dict(width=width,format=precision,person=person,platform=device,
                         records=len(indices),complete=ok[indices].sum(),miss=(~ok[indices]).sum(),
                         split=split[indices].sum(),merged=merged[indices].sum()))
    byperson=pd.DataFrame(rows)
    write("group_people",byperson)
    summary=[]
    for (width,precision),g in byperson.groupby(["width","format"]):
        for key,sub in (("all",g),("android",g[g.platform=="android"]),("iphone",g[g.platform=="iphone"])):
            summary.append(dict(width=width,format=precision,platform=key,people=len(sub),
                perfect_people=sub.miss.eq(0).sum(),people_with_split=sub.split.gt(0).sum(),
                people_with_merge=sub.merged.gt(0).sum(),records=sub.records.sum(),
                correct=sub.complete.sum(),equal_person_pct=100*(sub.complete/sub.records).mean()))
    write("group_by_platform",summary)
    print(pd.DataFrame(summary).query("platform=='all' or (width==168 and format=='float32')").to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("cache",type=Path)
    run(parser.parse_args().cache)
