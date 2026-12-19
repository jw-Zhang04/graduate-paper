"""Union newly discovered links; create five blocked reruns and matched deletion controls."""
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from source_audit import RESULTS, development, cached_features
from partitions import head, loo, assign, split_indices, summary

OUT = RESULTS/"corrected"
SCHEMES = "FGHIJ"


def overlap_coverage(d, seq):
    rows = []
    for r in seq[(seq.tight_length >= 3)&(seq.tight_motion_corr > .99)].itertuples():
        row = dict(a=r.a, b=r.b, length=r.tight_length, start_a=r.tight_start_a, start_b=r.tight_start_b,
                   flip=r.flip, crosses=r.crosses, motion_corr=r.tight_motion_corr, mad=r.tight_mae)
        for key,k in (("student",8),("teacher",16)):
            def included(i, start):
                ticks = (2*np.arange(k)+1)*d.at[i,"decoded_frames"]//(2*k)
                return {int(t-start) for t in ticks if start <= t < start + r.tight_length}
            a,b = included(r.i,r.tight_start_a), included(r.j,r.tight_start_b)
            row.update({key+"_a":len(a), key+"_b":len(b), key+"_aligned":len(a & b)})
        rows.append(row)
    return pd.DataFrame(rows)


def union(d):
    dense = pd.read_csv(RESULTS/"all_frame_candidates.csv")
    initial = pd.read_csv(RESULTS/"overlap_candidates.csv")
    seq = pd.read_csv(RESULTS/"sequences_dense.csv")
    overlap_coverage(d, seq).to_csv(OUT/"sampled_overlap.csv", index=False)
    def pairs(df):
        return set(zip(df.i, df.j, df.flip))
    hits = pairs(dense) | pairs(initial[initial.strict_pairs > 0]) | pairs(seq[seq.screen_length > 0])
    assert pairs(seq) == pairs(dense) | pairs(initial)
    mask = [(i,j,flip) in hits for i,j,flip in zip(seq.i,seq.j,seq.flip)]
    kept = seq.loc[mask].copy()
    kept.to_csv(OUT/"guard_edges.csv", index=False)
    a, b = kept.group_a.to_numpy(), kept.group_b.to_numpy()
    n = int(d.group.max()+1)
    graph = coo_matrix((np.ones(len(kept)),(a,b)),shape=(n,n))
    _, components = connected_components(graph,directed=False)
    frame = d.rename(columns={"group":"orig_group"}).copy()
    frame["group"] = components[d.group.to_numpy()]
    # Keep labels of the merged components traceable by using the smallest old ID.
    frame["group"] = frame.groupby("group").orig_group.transform("min")
    assert frame.groupby("orig_group").group.nunique().eq(1).all()
    np.testing.assert_array_equal(frame.group.iloc[kept.i],frame.group.iloc[kept.j])
    counts = frame.groupby("group").agg(n=("label","size"),positive=("label","sum"),
                                      original_groups=("orig_group","nunique"),labels=("label","nunique"))
    print("groups",len(counts),"mixed",(counts.labels>1).sum(),"max",counts.n.max(),
          "new edges",len(kept), flush=True)
    counts.to_csv(OUT/"components.csv")
    return frame


def create_partitions(d):
    tab = d[["clip","orig_group","group","label","index"]].copy()
    for i,s in enumerate(SCHEMES):
        tab[s] = assign(d, 3121208+i, balanced=s!="J")
        assert tab.groupby("group")[s].nunique().eq(1).all()
    for f in range(4):
        va = d.fold == f
        purge = ~va & d.group.isin(d.group[va])
        random = np.zeros(len(d), dtype=bool)
        rng = np.random.default_rng(4121208+f)
        for label in (0,1):
            n = int((purge & d.label.eq(label)).sum())
            available = np.flatnonzero(~va & ~purge & d.label.eq(label))
            random[rng.choice(available, size=n, replace=False)] = True
        for s,drop in (("K",purge),("L",random)):
            tab[s+str(f)] = np.where(va, 1, np.where(drop,-1,0))
            assert (tab[s+str(f)].eq(1) == va).all()
        assert np.array_equal(np.bincount(d.label[purge]), np.bincount(d.label[random]))
    return tab


def read_corrected():
    table = pd.read_csv(OUT/"partitions.csv")
    d = development().rename(columns={"group":"orig_group"})
    np.testing.assert_array_equal(d[["clip","orig_group","label","index"]], table[["clip","orig_group","label","index"]])
    d["group"] = table.group
    return d, table


def refit(d, table):
    x, y = cached_features(d), d.label.to_numpy()
    samples, metrics, folds = [], [], []
    for s in SCHEMES+"KL":
        for f in range(4):
            for inner in ([False, True] if s in SCHEMES else [False]):
                tr, va = split_indices(d,table,s,f,inner)
                assert len(set(tr) & set(va)) == 0
                if s != "L":
                    assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[va])
                if inner:
                    assert table[s].iloc[np.r_[tr,va]].ne(f).all()
                ids = np.r_[tr,va]
                with threadpool_limits(limits=1 if inner else 20, user_api="blas"):
                    m = head(x,y,tr,ids)
                key = dict(scheme=s, fold=f, inner=inner)
                a, b = m[:len(tr)], m[len(tr):]
                for subset,z,ix in (("train",a,tr),("val",b,va)):
                    metrics.append(dict(**key, subset=subset, **summary(y[ix], z)))
                out = pd.DataFrame(dict(**key, row=tr, raw=a[:,0], flip=a[:,1]))
                if s in SCHEMES and not inner:
                    oof = loo(d,x,tr)
                    out["loo_raw"],out["loo_flip"] = oof.T
                    metrics.append(dict(**key, subset="loo", **summary(y[tr],oof)))
                samples.append(out)
                folds.append(dict(**key, train_n=len(tr), val_n=len(va), val_pos=y[va].sum(),
                                  train_pos=y[tr].sum(), tail=len(tr)%32 or 32, val_groups=d.group.iloc[va].nunique(),
                                  train_groups=d.group.iloc[tr].nunique(),
                                  shared_new_groups=len(set(d.group.iloc[tr]) & set(d.group.iloc[va]))))
        print("fitted",s,flush=True)
    pd.concat(samples).to_csv(OUT/"hints.csv.gz", index=False)
    pd.DataFrame(metrics).to_csv(OUT/"teachers.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT/"folds.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    d = union(development())
    table = create_partitions(d)
    table.to_csv(OUT/"partitions.csv", index=False)
    with threadpool_limits(limits=1):
        refit(d, table)
