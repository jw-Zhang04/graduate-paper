"""Check the compact out-of-fold releases without any retraining or local fit directories."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from source_audit import RESULTS, development
from regroup import OUT, read_corrected
from partitions import GRID, split_indices
from collect import KEY, predictions, read_scores
from analyze_runs import check_ledger

ORIGINAL="replay primary inner tail drop precision mechanism cross hybrid pro".split()
CORRECTED="primary purge random strict inner tail drop mechanism hybrid pro loo_more".split()


def verify(stage,root):
    if root==OUT:
        d,table=read_corrected()
    else:
        d,table=development(),pd.read_csv(root/"partitions.csv")
    pred=predictions(root,stage)
    scores=read_scores(root,stage)
    assert scores.stage.eq(stage).all() and not scores.duplicated(KEY+["epoch"]).any()
    check_ledger(root,stage,scores)
    references={}
    for s,f in scores.groupby(["scheme","fold"]).groups:
        tr,va=split_indices(d,table,s,f,inner=stage=="inner")
        assert not np.intersect1d(tr,va).size
        references[s,f]=va
    truth=d.label.to_numpy()
    # Reconstruct F1 from the confusion matrix, AUC from per-positive search ranks, NLL via logaddexp.
    rows=[]
    for (s,f,seed,order,arm),(ids,margins) in pred.items():
        assert np.array_equal(ids,references[s,f])
        y=truth[ids]
        assert np.all(np.isfinite(margins)) and margins.shape==(len(GRID),len(y))
        for epoch,m in zip(GRID,margins):
            z=(m>0).astype(int)
            cm=np.bincount(2*y+z,minlength=4).reshape(2,2)
            f1=np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))
            neg=np.sort(m[y==0])
            a=m[y==1]
            auc=np.mean(np.searchsorted(neg,a,"left")+np.searchsorted(neg,a,"right"))/(2*len(neg))
            logp=np.logaddexp(0,m)-m*y
            rows.append(dict(stage=stage,scheme=s,fold=f,seed=seed,order=order,arm=arm,epoch=epoch,
                             n=len(y),f1=f1,auc=auc,acc=np.mean(z==y),nll=logp.mean()))
    key=KEY+["epoch"]
    x=pd.DataFrame(rows).set_index(key).sort_index()
    b=scores.set_index(key).sort_index()
    pd.testing.assert_index_equal(x.index,b.index)
    err=(x-b[x.columns]).abs().max()
    assert err.max()<1e-9,(stage,err)
    return dict(archive=root.name,stage=stage,models=len(pred),checkpoints=len(x),
                validation_predictions=x.n.sum(),max_abs_error=err.max())


def main(completed_only):
    all_rows=[]
    for root,stages in ((RESULTS,ORIGINAL),(OUT,CORRECTED)):
        for stage in stages:
            if completed_only and not (root/f"predictions_{stage}.npz").exists():
                continue
            all_rows.append(verify(stage,root))
    frame=pd.DataFrame(all_rows)
    print(frame.groupby("archive")[["models","checkpoints","validation_predictions"]].sum())
    print("maximum discrepancy",frame.max_abs_error.max(),flush=True)
    if not completed_only:
        assert len(frame)==len(ORIGINAL)+len(CORRECTED)
        frame.to_csv(RESULTS/"verified_models.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--completed-only",action="store_true")
    with threadpool_limits(limits=1):
        main(parser.parse_args().completed_only)
