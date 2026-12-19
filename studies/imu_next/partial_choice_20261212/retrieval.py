"""Nearest training sound diagnostics. No classifier labels enter the query or ranking."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from design import HERE, PRIVATE, LEVELS, meta, save


def measure(query, bank, scale):
    nr = len(query)
    n = 2*nr
    assert bank.shape == (nr,4,52)
    d = cdist(query.reshape(n,52)/scale, bank.reshape(-1,52)/scale)/np.sqrt(52)
    anchor = 4*np.repeat(np.arange(nr),2)
    own = d[np.arange(n),anchor]
    best = d.min(axis=1)
    number_equal = (d == best[:,None]).sum(axis=1)
    d[np.arange(n),anchor] = np.inf
    other = d.min(axis=1)
    same_group = d.reshape(n,nr,4)[np.arange(n),anchor//4,1:].min(axis=1)
    assert (other <= same_group).all()
    return best, own, other, same_group, number_equal


def main(cache):
    table = meta("dev")
    with np.load(cache/PRIVATE/"dev.npz") as src:
        np.testing.assert_array_equal(src["record"],table.record)
        natural, query = src["natural"].astype(float), src["shifts"].astype(float)
    ix = pd.Index(table.record)
    ref = pd.read_csv(HERE/"diagnostics"/"competitor_pairs.csv").set_index(["record","h","end"])
    runs = []
    roles = pd.read_csv(HERE/"roles.csv")
    for (d,r), role in roles.groupby(["direction","round"]):
        a,b,c = (ix.get_indexer(role[key]) for key in "ABC")
        options = {"main":c}
        if d == 0:
            for kind in ("near","far"):
                rec = [ref.loc[(i,0,0),kind+"_record"] for i in role.A]
                options[kind] = ix.get_indexer(rec)
        for kind,other in options.items():
            assert (other>=0).all() and not np.intersect1d(a,other).size
            bank = np.concatenate([natural[a,1:2],natural[other]],axis=1)
            scale = (bank.reshape(-1,52) if kind=="main" else bank[:,0]).std(axis=0)
            scale[scale == 0] = 1
            for j,h in enumerate(LEVELS):
                best, own, rival, local, equal = measure(query[a,j],bank,scale)
                auc = np.nan
                if kind=="main":
                    assert not np.intersect1d(b,np.r_[a,other]).size
                    other_best = measure(query[b,j],bank,scale)[0]
                    auc = roc_auc_score(np.repeat([1,0],len(own)), -np.r_[best,other_best])
                else:
                    keys = pd.MultiIndex.from_product([role.A,[h],[0,2]])
                    expected = ref.loc[keys,"M_"+kind].to_numpy()
                    np.testing.assert_allclose(local-own,expected,rtol=0,atol=1e-8)
                runs.append(dict(condition=kind,direction=d,rotation=r,h=h,
                                 training=bank.size//52,queries=len(own),
                                 own_closest=int((own<rival).sum()),tied_at_min=int((equal>1).sum()),
                                 local_closest=int((own<local).sum()),margin_all=np.mean(rival-own),
                                 margin_local=np.mean(local-own),mean_dist=own.mean(),auc=auc))
    raw = pd.DataFrame(runs)
    save(raw,"diagnostics/retrieval_runs.csv")
    out = raw.groupby(["condition","h"],as_index=False).agg(
        runs=("rotation","size"),queries=("queries","sum"),unique_top1=("own_closest","sum"),
        local_top1=("local_closest","sum"),ties=("tied_at_min","sum"),margin=("margin_all","mean"),
        local_margin=("margin_local","mean"),auc=("auc","mean"),
        auc_min=("auc","min"),auc_max=("auc","max"))
    out["recall"] = out.unique_top1/out.queries
    save(out,"diagnostics/retrieval.csv")


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("cache",type=Path)
    with threadpool_limits(limits=1):
        main(ap.parse_args().cache)
