"""Propose recording groups from one table of high-precision mean/std/min/max summaries.

The grouping is for split construction and manual review only. The group numbers are
not classifier features or participant identifiers.
"""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from audit_pairs import read_table


def group_rows(audio,max_rows=3,mode="bounded"):
    """Join identical rows, then use shared channel extrema. No provenance inputs."""
    x=np.asarray(audio,dtype=np.float32)
    if x.ndim!=2 or not len(x) or x.shape[1]!=52 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty table of 52 finite float32 values per row")
    if mode not in ("bounded","exact","unlimited") or max_rows<2:
        raise ValueError("Invalid mode or maximum group size")
    parent=list(range(len(x)))

    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i

    def link(i,j):
        u,v=root(i),root(j)
        if u!=v:
            parent[max(u,v)]=min(u,v)

    first={}
    for i,row in enumerate(x):
        key=tuple(row)
        link(first.setdefault(key,i),i)
    if mode!="exact":
        pairs=defaultdict(int)
        for column,arr in enumerate(x[:,26:].T):
            hits=defaultdict(list)
            for i,value in enumerate(arr):
                hits[value].append(i)
            for locations in hits.values():
                if len(locations)<2 or (mode=="bounded" and len(locations)>max_rows):
                    continue
                bit=1<<(column%13)
                for ij in combinations(locations,2):
                    pairs[ij]|=bit
        for (i,j),mask in pairs.items():
            if mask.bit_count()>=2:
                link(i,j)
    # Canonical group numbering in order of first occurrence; the membership has no order dependence.
    return np.unique([root(i) for i in range(len(x))],return_inverse=True)[1].ravel()


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("summary",type=Path,help="Exactly 52 columns, in mean/std/min/max order")
    parser.add_argument("output",type=Path,help="New row index to group CSV")
    parser.add_argument("--max-rows",type=int,default=3,help="Known upper bound on rows per source")
    args=parser.parse_args()
    try:
        _,x=read_table(args.summary)
        groups=group_rows(x,args.max_rows)
        size=np.bincount(groups)
        pd.DataFrame(dict(row=np.arange(len(x)),group=groups,rows_in_group=size[groups],
                          exceeds_bound=(size[groups]>args.max_rows).astype(int))).to_csv(
                              args.output,index=False,mode="x")
        print(f"{len(x)} rows, {len(size)} groups, {(size==1).sum()} singletons, "
              f"{(size>args.max_rows).sum()} oversized groups. Verify sources before use.")
    except FileExistsError:
        parser.error("Output exists. Use a new filename.")
    except ValueError as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
