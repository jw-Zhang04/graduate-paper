"""Rebuild groups with sorted equality classes and SciPy sparse graph components."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STARTS = {84:(0,87,173),126:(0,66,131),168:(0,45,89),257:(0,0,0)}


def summaries(frames,width):
    blocks = []
    for start in STARTS[width]:
        x = frames[:,start:start+width,:]
        assert x.shape[1:] == (width,13)
        blocks.append(np.concatenate([f(x,axis=1) for f in (np.mean,np.std,np.min,np.max)],axis=1))
    return np.stack(blocks,axis=1).astype(np.float32)


def batches(folder):
    for part,n in (("dev",582),("locked",512),("transfer",419)):
        with np.load(folder/"width"/f"{part}.npz") as z:
            assert len(np.unique(z["record"])) == n
            widths,values = z["lengths"],z["audio"]
            np.testing.assert_array_equal(widths,[84,168,257])
            assert values.shape == (3,n,3,52)
            for width,rows in zip(widths,values):
                yield part,int(width),False,rows
    # The earlier cohort kept balanced groups of three. Reuse its used column, never resample.
    past = folder/"prospective"
    source = pd.read_csv(past/"quality.csv")
    picked = source[source.used==1]
    assert len(picked)==666 and picked.quality.eq("ok").all()
    frames = np.stack([pd.read_csv(past/"raw"/f"{i:04}.dat",header=None,nrows=257)
                       .dropna(axis=1,how="all").to_numpy() for i in picked.index])
    assert frames.shape==(666,257,13) and np.isfinite(frames).all()
    for width in (84,168,257):
        yield "prospective",width,False,summaries(frames,width)
    newest = folder/"group_holdout"/"extract.npz"
    if not newest.is_file():
        print("No group_holdout archive; rerun this command once it is available.")
        return
    with np.load(newest) as z:
        frames = z["frames"]
    assert frames.shape[1:]==(257,13) and len(frames)>0 and np.isfinite(frames).all()
    for width in STARTS:
        rows = summaries(frames,width)
        yield "group_holdout",width,False,rows
        if width==168:
            yield "group_holdout",width,True,np.round(rows.astype(float),2)


def equal_pairs(values):
    # Integer code i*n+j represents the unordered pair of distinct rows i<j.
    n = len(values)
    _,keys,counts = np.unique(values,axis=0,return_inverse=True,return_counts=True)
    ordered = np.argsort(keys.reshape(-1),kind="stable")
    ends = np.cumsum(counts)
    for j in np.flatnonzero(counts>1):
        equal = ordered[ends[j]-counts[j]:ends[j]]
        i,k = np.triu_indices(len(equal),1)
        yield len(equal), equal[i]*n+equal[k]


def components(n,edges):
    a,b = np.divmod(np.fromiter(edges,dtype=np.int64),n)
    graph = coo_matrix((np.ones(len(a),dtype=np.uint8),(a,b)),shape=(n,n))
    return connected_components(graph,directed=False,return_labels=True)[1]


def partitions(x):
    # The three alternatives see only the unordered N-by-52 summary table.
    exact = set()
    for _,codes in equal_pairs(x):
        exact.update(codes)
    yield "exact",components(len(x),exact)
    unrestricted,limited = [],[]
    for channel in range(13):
        all_hits,rare_hits = set(),set()
        for j in (26+channel,39+channel):
            for size,codes in equal_pairs(x[:,j]):
                all_hits.update(codes)
                if size<=3:
                    rare_hits.update(codes)
        unrestricted.extend(all_hits)
        limited.extend(rare_hits)
    for name,codes in (("unfiltered",unrestricted),("capped",limited)):
        pairs,nvotes = np.unique(codes,return_counts=True)
        yield name,components(len(x),exact.union(pairs[nvotes>=2]))


def canonical(labels):
    # Index a component by its earliest original row; fully equivalent to testing all row pairs.
    first = np.full(len(labels),len(labels),dtype=np.int64)
    np.minimum.at(first,labels,np.arange(len(labels)))
    return first[labels]


def counts(labels):
    n = len(labels)//3
    table = labels.reshape(n,3)
    sizes = np.bincount(labels)
    split = (table[:,1:]!=table[:,:1]).any(axis=1)
    # A segment can simultaneously be split and have a piece merged with another segment.
    memberships = np.unique(np.column_stack((np.repeat(np.arange(n),3),labels)),axis=0)
    sources = np.bincount(memberships[:,1])
    merged = (sources[table]>1).any(axis=1)
    intact = ~split & ~merged
    np.testing.assert_array_equal(intact,~split & (sizes[table[:,0]]==3))
    tp = sum(int((table[:,i]==table[:,j]).sum()) for i,j in combinations(range(3),2))
    predicted = int((sizes*(sizes-1)//2).sum())
    assert tp <= predicted and tp <= n*3
    return dict(records=n,windows=len(labels),exact_records=int(intact.sum()),
                split_records=int(split.sum()),merged_records=int(merged.sum()),
                split_and_merged=int((split & merged).sum()),components=len(sizes),
                merged_components=int((sources>1).sum()),largest=int(sizes.max()),
                singletons=int((sizes==1).sum()),over_three=int((sizes>3).sum()),
                true_pairs=n*3,predicted_pairs=predicted,tp=tp,fp=predicted-tp,fn=n*3-tp,
                precision=tp/predicted if predicted else np.nan,recall=tp/(n*3))


def run(cache):
    rows = []
    for batch,width,rounded,features in batches(cache/ROOT.name):
        x = features.reshape(-1,52)
        assert np.isfinite(x).all()
        identity = dict(partitions(x))
        order = np.random.default_rng(121216).permutation(len(x))
        for rule,permuted in partitions(x[order]):
            restored = permuted[np.argsort(order)]
            original = identity[rule]
            np.testing.assert_array_equal(canonical(restored),canonical(original))
            rows.append(dict(batch=batch,width=width,rounded2=int(rounded),rule=rule,
                             shuffle_seed=121216,partition_differences=0,**counts(original)))
    table = pd.DataFrame(rows)
    table.to_csv(HERE/"verification_groups.csv",index=False,float_format="%.12g")
    print("Verified original and permuted rows",len(table),"pairs of partitions")
    print(table.loc[table.rule=="capped",[
        "batch","width","rounded2","records","exact_records","split_records","merged_records",
        "largest","singletons","tp","fp","fn"]].to_string(index=False))


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("cache",type=Path)
    with threadpool_limits(limits=1):
        run(parser.parse_args().cache)
