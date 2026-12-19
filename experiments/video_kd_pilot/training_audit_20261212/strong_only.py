"""Sensitivity using only high-motion contiguous runs for extra blocking."""
import argparse
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from partitions import assign, head, SEEDS, split_indices, summary
from source_audit import RESULTS, DATA, cached_features, development
from regroup import OUT

NAMES = "MNO"


def make():
    d = development()
    seq = pd.read_csv(RESULTS/"sequences_dense.csv")
    edges = seq[(seq.tight_length>=3)&(seq.tight_motion_corr>.99)]
    n = int(d.group.max())+1
    graph = coo_matrix((np.ones(len(edges)),(edges.group_a,edges.group_b)),shape=(n,n))
    _,groups=connected_components(graph,directed=False)
    d = d.rename(columns={"group":"orig_group"})
    d["group"] = groups[d.orig_group.to_numpy()]
    d["group"] = d.groupby("group").orig_group.transform("min")
    assert d.groupby("group").label.nunique().eq(1).all()
    table = d[["clip","orig_group","group","label","index"]].copy()
    parts,stats = [],[]
    y=d.label.to_numpy()
    x=cached_features(d)
    print(len(edges),"pairs",d.group.nunique(),"groups",flush=True)
    for k,s in enumerate(NAMES):
        table[s] = assign(d,6121208+k)
        assert np.array_equal(table[s].iloc[edges.i].to_numpy(),table[s].iloc[edges.j].to_numpy())
        for f in range(4):
            tr,va=split_indices(d,table,s,f)
            with threadpool_limits(limits=20,user_api="blas"):
                m=head(x,y,tr,np.r_[tr,va])
            train=m[:len(tr)]
            parts.append(pd.DataFrame(dict(scheme=s,fold=f,inner=False,row=tr,raw=train[:,0],flip=train[:,1])))
            stats.append(dict(scheme=s,fold=f,n=len(va),pos=int(y[va].sum()),**summary(y[va],m[len(tr):])))
        print("fitted",s,flush=True)
    table.to_csv(OUT/"strong_partitions.csv",index=False)
    pd.DataFrame(stats).to_csv(OUT/"strong_teachers.csv",index=False)
    pd.concat(parts).to_csv(OUT/"strong_hints.csv.gz",index=False)


def read_strong():
    table=pd.read_csv(OUT/"strong_partitions.csv")
    d=development().rename(columns={"group":"orig_group"})
    np.testing.assert_array_equal(d[["clip","orig_group","label","index"]],table[["clip","orig_group","label","index"]])
    d["group"]=table.group
    return d,table


def train():
    from students import configure, fold_data, fit
    configure()
    d,table=read_strong()
    hints=pd.read_csv(OUT/"strong_hints.csv.gz", float_precision="round_trip")
    pixels=np.load(DATA/"rlvs_full_rgb.npy",mmap_mode="r")
    rows=[]
    for s in NAMES:
        for f in range(4):
            data=fold_data(d,table,hints,pixels,s,f)
            for seed in SEEDS[:6]:
                for arm in ("ce","kd"):
                    r=fit("strong",s,f,seed,arm,seed,data)
                    rows.append({**r["config"],"seconds":r["seconds"]})
            print("strong",s,f,len(rows),flush=True)
    pd.DataFrame(rows).to_csv(OUT/"runs_strong.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","train"))
    if parser.parse_args().stage=="prepare":
        make()
    else:
        train()
