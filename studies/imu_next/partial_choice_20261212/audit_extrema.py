"""Flag possible shared frames in two tables using paired channel-wise minima and maxima.

No timestamps, labels or recording IDs are needed. All numeric values are compared at
float32 precision. A hit flags a candidate for review, not proven overlap.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def audit(reference, query, drop_repeats=True):
    """Input columns are [min_1 ... min_d max_1 ... max_d] with a shared channel order."""
    train, test = (np.asarray(z,dtype=np.float32) for z in (reference,query))
    if train.ndim!=2 or test.ndim!=2 or not len(train) or not len(test):
        raise ValueError("Expected two nonempty 2D arrays")
    n = train.shape[1]//2
    if n<2 or 2*n!=train.shape[1] or test.shape[1]!=2*n:
        raise ValueError("Supply paired minimum and maximum columns for at least two channels")
    for matrix in (train,test):
        if not np.isfinite(matrix).all() or np.any(matrix[:,:n]>matrix[:,n:]):
            raise ValueError("Check for missing values, out-of-range data and incorrectly paired extrema")
    lookup=[]
    for col in train.T:
        locations=defaultdict(list)
        for i,value in enumerate(col):
            locations[value].append(i)
        lookup.append({k:v for k,v in locations.items() if not drop_repeats or len(v)==1})
    rows=[]
    for j,z in enumerate(test):
        votes=Counter()
        for k in range(n):
            lo=lookup[k].get(z[k],())
            hi=lookup[k+n].get(z[k+n],())
            votes.update(set(lo).union(hi))
        maximum=max(votes.values(),default=0)
        candidates=sum(score>=2 for score in votes.values())
        leaders=[i for i,count in votes.items() if count==maximum]
        winner=leaders[0] if candidates and len(leaders)==1 else -1
        rows.append((j,maximum,candidates,int(candidates>0),int(candidates>0 and len(leaders)>1),winner))
    return pd.DataFrame(rows,columns=["query_row","votes","candidates","flag","tie","reference_row"])


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path,help="Training summary CSV")
    parser.add_argument("query",type=Path,help="Validation summary CSV")
    parser.add_argument("out",type=Path,help="New CSV with zero-based row numbers")
    parser.add_argument("--min-cols",nargs="+",required=True,help="Minimum columns in channel order")
    parser.add_argument("--max-cols",nargs="+",required=True,help="Maximum columns in identical order")
    parser.add_argument("--retain-repeats",action="store_true",
                        help="Use the initial rule, counting even values repeated in a training column")
    args=parser.parse_args()
    names=args.min_cols+args.max_cols
    if len(args.min_cols)!=len(args.max_cols) or len(set(names))!=len(names):
        parser.error("Provide the same number of minimum and maximum columns, without duplication")
    def read(path):
        return pd.read_csv(path,usecols=names,float_precision="round_trip")[names].to_numpy()
    result=audit(read(args.reference),read(args.query),not args.retain_repeats)
    result.to_csv(args.out,index=False,mode="x")
    print(f"{len(result)} queries, {result.flag.sum()} flagged, {result.tie.sum()} ties")


if __name__=="__main__":
    main()
