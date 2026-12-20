"""Postprocess completed stages. Never infer completion from a partial directory."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from source_audit import RESULTS
from regroup import OUT
from collect import score_stage
import diagnose
import dynamics
import nested
import policies
import sensitivity
import uncertainty
import pro_compare


def check_ledger(root,stage,scores):
    records=pd.read_csv(root/f"runs_{stage}.csv")
    assert len(scores)==5*len(records)
    if stage=="tail":
        folds=pd.read_csv(root/"folds.csv")
        use=(~folds.inner)&folds.scheme.isin(list("FGHIJ" if root==OUT else "ABCDE"))
        count=int((folds["tail"][use]<16).sum())*12
    else:
        count=dict(replay=29,primary=480,inner=240,drop=240,mechanism=600,hybrid=240,mapping=720,
                   cross=96,strict=48,precision=48,random=12,strong=144,purge=96,
                   fixed_time=240,jitter=240,aligned=240,dense16=240,repeat16=240,
                   classmean=240,fresh=240,shared0=240,shared1=240,
                   loo_more=120,loo_test=288,inner_loo=120,pro=240 if root==OUT else 48)[stage]
    assert len(records)==count,(stage,len(records),count)
    if stage=="mapping":
        assert root==OUT and records.groupby(["scheme","fold","seed","order"]).arm.nunique().eq(6).all()
    elif stage in ("loo_more","loo_test","inner_loo","classmean","shared0","shared1"):
        n=4 if stage=="loo_test" else 1
        assert root==OUT and records.groupby(["scheme","fold","seed","order"]).arm.nunique().eq(n).all()
    elif stage not in ("random","pro","mechanism","replay"):
        assert records.groupby(["scheme","fold","seed","order"]).arm.nunique().eq(2).all()
    cols=["train_f1","train_nll","f1","auc","acc","nll"]
    assert np.isfinite(scores[cols].to_numpy()).all()
    print(root.name,stage,len(records),"models",flush=True)


def process(stage,corrected):
    root=OUT if corrected else RESULTS
    scores=score_stage(stage,corrected)
    check_ledger(root,stage,scores)
    if stage=="primary":
        diagnose.main(corrected)
    if stage=="inner":
        nested.main(corrected)
        policies.evaluate(root)
    if stage=="tail":
        sensitivity.tail(root)
    if stage=="hybrid":
        sensitivity.controls(root)
    if stage=="cross":
        sensitivity.order_effect()
    if stage in ("primary","tail","mechanism","purge","strict","fixed_time","jitter","replay","repeat16","dense16"):
        dynamics.collect(root,[stage],stage)
    if stage in ("primary","mechanism","hybrid","tail","drop","strict","precision","purge","strong","fixed_time","jitter","repeat16","dense16"):
        uncertainty.analyze(root,stage,uncertainty.DRAWS)
    if stage=="pro":
        pro_compare.compare(root)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stages",nargs="+")
    parser.add_argument("--corrected",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        for stage in args.stages:
            process(stage,args.corrected)
