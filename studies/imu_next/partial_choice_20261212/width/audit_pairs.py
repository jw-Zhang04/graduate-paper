"""List suspicious training pairs from 52-column MFCC summaries, without any source metadata."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np
import pandas as pd

RULES = ("exact","unfiltered","unique","exact_or_unique","exact_or_bidir")


def candidate_sets(train, query):
    # Retain all posting lists. Channel bit i represents min_i OR max_i, never two votes.
    exact = defaultdict(set)
    postings = [defaultdict(list) for _ in range(26)]
    counts = [Counter(col) for col in query[:,26:].T]
    for i,record in enumerate(train):
        exact[tuple(record)].add(i)
        for j,value in enumerate(record[26:]):
            postings[j][value].append(i)
    for target in query:
        same = exact.get(tuple(target),set())
        raw, forward, reverse = defaultdict(int), defaultdict(int), defaultdict(int)
        for j,value in enumerate(target[26:]):
            indices = postings[j].get(value,())
            bit = 1 << (j%13)
            for i in indices:
                raw[i] |= bit
                if len(indices)==1:
                    forward[i] |= bit
                if counts[j][value]==1:
                    reverse[i] |= bit
        unfiltered, direct, swapped = (
            {i for i,bits in scores.items() if bits.bit_count()>=2}
            for scores in (raw,forward,reverse))
        assert direct <= unfiltered and swapped <= unfiltered
        yield same,unfiltered,direct,same | direct,same | direct | swapped


def read_table(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        names=next(csv.reader(stream),[])
    if len(names)!=52 or len(set(names))!=52 or not all(names):
        raise ValueError("A header with exactly 52 distinct names is required: 13 mean, std, min and max")
    table=pd.read_csv(path,encoding="utf-8-sig",float_precision="round_trip")
    if not isinstance(table.index,pd.RangeIndex):
        raise ValueError("Unexpected extra fields or index column")
    x=table.to_numpy(dtype=np.float32)
    if not len(x) or not np.isfinite(x).all() or (x[:,13:26]<0).any() or (x[:,26:39]>x[:,39:]).any():
        raise ValueError("Expected nonempty finite summaries, nonnegative std and matching minimum/maximum columns")
    return names,x


def scan(train,query,path):
    a,r=read_table(train)
    b,q=read_table(query)
    if a!=b:
        raise ValueError("Reference and query must use the same column names and order")
    flagged=pairs=0
    with path.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["query_row","reference_row",*RULES])
        for i,sets in enumerate(candidate_sets(r,q)):
            flagged+=bool(sets[-1])
            for j in sorted(set.union(*sets)):
                writer.writerow([i,j,*[int(j in s) for s in sets]])
                pairs+=1
    print(f"{len(q)} queries, {flagged} flagged by exact_or_bidir, {pairs} pairs in any rule")


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("reference",type=Path)
    ap.add_argument("query",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    try:
        scan(args.reference,args.query,args.out)
    except FileExistsError:
        ap.error("Output exists. Use a new filename.")
    except ValueError as exc:
        ap.error(str(exc))
