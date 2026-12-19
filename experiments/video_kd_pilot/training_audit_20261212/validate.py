"""Independent direct checks on membership, arithmetic, tied ranks, group weights and differences."""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from source_audit import RESULTS, LOCAL, development
from partitions import OLD, partitions, SEEDS, GRID, split_indices
from regroup import OUT, read_corrected, create_partitions
from uncertainty import get, draw_weights, DRAWS, contrast, evaluate_pair, FIELDS
from collect import read_scores

def native_score(y,m,sample_weight):
    pred = m>0
    present=np.unique(y[sample_weight>0]).size
    return np.array([f1_score(y,pred,sample_weight=sample_weight,average="macro",labels=[0,1],zero_division=0),
                     roc_auc_score(y,m,sample_weight=sample_weight) if present==2 else np.nan,
                     np.average(pred==y,weights=sample_weight),
                     np.average(np.logaddexp(0,m*(1-2*y)),weights=sample_weight)])


def check_paired():
    d,table = read_corrected()
    np.testing.assert_array_equal(create_partitions(d),table)
    original = partitions(development())
    np.testing.assert_array_equal(original,pd.read_csv(RESULTS/"partitions.csv"))
    groups = np.unique(d.group,return_inverse=True)[1].ravel()
    weights = draw_weights(d.group.nunique(),DRAWS)
    labels = d.label.to_numpy()
    def getter(s,f,seed):
        return (get(RESULTS,"replay",s,f,seed,"kd",30), get(RESULTS,"replay",s,f,seed,"ce",30))
    rows,cells = contrast("kd-ce_30","A",OLD,getter,groups,labels,weights,DRAWS)
    info = pd.DataFrame(rows)
    info.to_csv(RESULTS/"intervals_replay.csv", index=False)
    print(info[["metric","estimate","group_low","group_high","valid","omit_min","omit_max"]])
    print("per fold",pd.DataFrame(cells).groupby("fold")[FIELDS].mean().round(5))
    old = pd.read_csv(RESULTS/"scores_replay.csv.gz")
    delta = old[old.epoch.eq(30)].groupby("arm")[FIELDS].mean()
    np.testing.assert_allclose(delta.loc["kd"]-delta.loc["ce"],info.estimate,atol=2e-12,rtol=0)
    for f in range(4):
        va = np.flatnonzero(d.fold.to_numpy()==f)
        left = np.stack([getter("A",f,k)[0][1] for k in OLD])
        right = np.stack([getter("A",f,k)[1][1] for k in OLD])
        rng = np.random.default_rng(1121214+f)
        ix = np.r_[0,1+rng.integers(weights.shape[1],size=2),
                  rng.integers(1+weights.shape[1],len(weights),size=10)]
        # Rounding artificially creates many ties to exercise the half-credit rule.
        missing=np.ones(weights.shape[1])
        missing[np.unique(groups[va][labels[va]==0])]=0
        test_weights=np.vstack([weights[ix],missing])
        for dec in (None,0):
            a,b = (left,right) if dec is None else (left.round(dec),right.round(dec))
            est,_=evaluate_pair(labels[va],groups[va],a,b,test_weights)
            for i,w in enumerate(test_weights):
                ww=w[groups[va]]
                if not np.any(ww):
                    assert np.isnan(est[i]).all()
                    continue
                expected=np.mean([native_score(labels[va],x,ww)-native_score(labels[va],z,ww)
                                  for x,z in zip(a,b)],axis=0)
                np.testing.assert_allclose(est[i],expected,atol=1e-12,rtol=0)
    print("paired weights, ties, old and new membership OK",flush=True)


def verify_splits(root):
    d,table = read_corrected() if root==OUT else (development(),pd.read_csv(RESULTS/"partitions.csv"))
    folds=pd.read_csv(root/"folds.csv")
    hints=pd.read_csv(root/"hints.csv.gz")
    for r in folds.itertuples():
        s,f=r.scheme,r.fold
        tr,va=split_indices(d,table,s,f,r.inner)
        rows=hints[(hints.scheme==s)&(hints.fold==f)&(hints.inner==r.inner)]
        assert np.array_equal(rows.row,tr) and len(tr)==r.train_n and len(va)==r.val_n
        assert np.isfinite(rows[["raw","flip"]]).all().all()
        if s in ("K","L"):
            assert rows[["loo_raw","loo_flip"]].isna().all().all()
        if s in "ABCDEFGHIJ":
            assert np.intersect1d(tr,va).size==0
            assert not set(d.group.iloc[tr]).intersection(d.group.iloc[va])
            if r.inner:
                assert (table[s].iloc[np.r_[tr,va]]!=f).all()
                assert len(tr)+len(va)==(table[s]!=f).sum()
            else:
                assert np.isfinite(rows[["loo_raw","loo_flip"]]).all().all()
                assert len(tr)+len(va)==len(d)
    print("training/validation memberships",root.name,len(folds),flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        check_paired()
        for root in (RESULTS,OUT):
            verify_splits(root)
