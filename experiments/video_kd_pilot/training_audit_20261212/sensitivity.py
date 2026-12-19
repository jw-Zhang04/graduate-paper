"""Separate batch order, initialization, tail weighting, and supervision controls."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from collect import read_scores, METRICS
from source_audit import RESULTS
from partitions import SEEDS
from regroup import OUT


def order_effect():
    base=read_scores(RESULTS,"primary")
    diag=base[(base.scheme=="A") & base.seed.isin(SEEDS[:4])]
    full=pd.concat([diag,read_scores(RESULTS,"cross")],ignore_index=True)
    assert len(full)==4*4*4*5*2
    rows=[]
    for (epoch,fold),a in full.groupby(["epoch","fold"]):
        for metric in ("f1","auc","nll"):
            table=a.pivot(index=["seed","order"],columns="arm",values=metric)
            assert len(table)==16 and not table.isna().any().any()
            table["kd-ce"]=table.kd-table.ce
            for arm in ("ce","kd","kd-ce"):
                m=table[arm].unstack().to_numpy()
                err=m-m.mean()
                init=err.mean(axis=1)
                batch=err.mean(axis=0)
                residual=err-init[:,None]-batch[None,:]
                total=(err**2).mean()
                parts=[np.mean(u**2) for u in (init,batch,residual)]
                np.testing.assert_allclose(sum(parts),total,atol=1e-12,rtol=0)
                rows.append(dict(fold=fold,epoch=epoch,metric=metric,arm=arm,mean=m.mean(),
                                 init_ss=parts[0],order_ss=parts[1],interaction_ss=parts[2],
                                 total_ss=total,init_sd_fixed_order=m.std(axis=0,ddof=1).mean(),
                                 order_sd_fixed_init=m.std(axis=1,ddof=1).mean()))
    detail=pd.DataFrame(rows)
    detail.to_csv(RESULTS/"cross_decomposition.csv",index=False)
    avg=detail.groupby(["epoch","metric","arm"]).mean(numeric_only=True).drop(columns="fold")
    for term in ("init","order","interaction"):
        avg[term+"_fraction"]=avg[term+"_ss"]/avg.total_ss
    avg.to_csv(RESULTS/"cross_means.csv")
    print(avg.loc[30][["init_fraction","order_fraction","interaction_fraction"]].round(3))


def tail(root):
    primary=read_scores(root,"primary")
    fixed=read_scores(root,"tail")
    ids=["scheme","fold","seed","arm","epoch"]
    metrics=METRICS+["train_f1","train_nll","raw_f1","raw_nll"]
    old=primary.set_index(ids)
    new=fixed.set_index(ids)
    diff=(new[metrics]-old.loc[new.index,metrics]).reset_index()
    assert len(diff)==len(fixed) and not diff.isna().any().any()
    sizes=pd.read_csv(root/"folds.csv").query("not inner")[["scheme","fold","tail"]]
    diff=diff.merge(sizes,on=["scheme","fold"],validate="m:1")
    assert diff["tail"].lt(16).all()
    stats=diff.groupby(["tail","arm","epoch"])[metrics].mean()
    stats.to_csv(root/"tail_effect_by_size.csv")
    diff.groupby(["scheme","fold","arm","epoch"])[metrics].mean().to_csv(root/"tail_by_fold.csv")
    print(stats.loc[stats.index.get_level_values("epoch")==30,["f1","auc","nll"]].round(4))


def controls(root):
    dfs=[]
    for stage in ("primary","mechanism","hybrid"):
        df=read_scores(root,stage)
        dfs.append(df[df.seed.isin(SEEDS[:6])])
    frame=pd.concat(dfs)
    key=["scheme","fold","seed","epoch"]
    size=frame.groupby(key).arm.nunique()
    assert size.eq(9).all() and len(frame)==len(size)*9
    frame.groupby(["epoch","arm"])[[*METRICS,"train_f1","train_nll"]].mean().to_csv(root/"control_means.csv")
    rows=[]
    for field in ("f1","auc","acc","nll"):
        z=frame.pivot(index=key,columns="arm",values=field)
        effects=pd.DataFrame(dict(exact_over_ce=z.kd-z.ce,
                                  hard_mix_over_ce=z.hard-z.ce,
                                  exact_over_hard_mix=z.kd-z.hard,
                                  exact_over_shuffle=z.kd-z.shuffle,
                                  tier_over_shuffle=z.tier-z.shuffle,
                                  exact_over_tier=z.kd-z.tier,
                                  shuffle_over_ce=z.shuffle-z.ce,
                                  tier_over_ce=z.tier-z.ce,
                                  loo_over_ce=z.loo-z.ce,loo_over_exact=z.loo-z.kd,
                                  low_over_high=z.low-z.high,
                                  interaction=z.kd-z.low-z.high+z["mean"]))
        np.testing.assert_allclose(effects.exact_over_ce, effects.exact_over_shuffle+effects.shuffle_over_ce,
                                   rtol=0,atol=1e-12)
        rows.append(effects.reset_index().assign(metric=field))
    all_rows=pd.concat(rows)
    cols=all_rows.columns.difference(key+["metric"])
    all_rows.groupby(["metric","epoch"])[cols].mean().to_csv(root/"decomposition.csv")
    all_rows.groupby(["metric","epoch","scheme"])[cols].mean().to_csv(root/"decomposition_by_scheme.csv")
    print(frame[frame.epoch==30].groupby("arm")[["f1","auc","nll","train_f1"]].mean().round(4))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stages",nargs="+",choices=("cross","tail","controls"))
    parser.add_argument("--corrected",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        root=OUT if args.corrected else RESULTS
        for stage in args.stages:
            if stage=="cross":
                assert not args.corrected
                order_effect()
            elif stage=="tail":
                tail(root)
            else:
                controls(root)
