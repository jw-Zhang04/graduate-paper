"""Separate held-out participant composition, seed effects and repeated-window errors."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from source_audit import RESULTS, LOCAL

OUT = RESULTS/"uci"


def pair_summary(scores,who):
    halves = scores[scores.method.isin(["ce","kd"])].copy()
    q=halves.pivot(index=["fold","seed","method","epoch"],columns="part",values=["f1","nll"])
    delta=q.xs(160,level="epoch")-q.xs(40,level="epoch")
    rows=[]
    for method,table in delta.groupby(level="method"):
        rows.append(dict(method=method,total=len(table),
            nll_opposite=int(((table["nll","train"]<0)&(table["nll","val"]>0)).sum()),
            f1_opposite=int(((table["f1","train"]>0)&(table["f1","val"]<0)).sum()),
            train_nll_delta=table["nll","train"].mean(),val_nll_delta=table["nll","val"].mean(),
            train_f1_delta=table["f1","train"].mean(),val_f1_delta=table["f1","val"].mean()))
    pd.DataFrame(rows).to_csv(OUT/"overfit.csv",index=False)
    people=who.groupby(["epoch","method","person"])[["f1","nll","acc"]].mean()
    people.to_csv(OUT/"subject_means.csv")
    fold_scores=halves[halves.part=="val"].groupby(["epoch","method","fold"])[["f1","acc","nll"]].mean()
    fold_scores.to_csv(OUT/"fold_means.csv")
    report=[]
    for epoch,df in halves[halves.part=="val"].groupby("epoch"):
        z=df.set_index(["seed","fold","method"])
        for metric in ("f1","acc","nll"):
            x=z[metric].unstack()
            x["kd-ce"]=x.kd-x.ce
            for method in x:
                split=x[method].groupby(level="fold").mean()
                seed=x[method].groupby(level="seed").mean()
                report.append(dict(epoch=epoch,metric=metric,method=method,mean=x[method].mean(),fold_sd=split.std(),
                    min_fold=split.min(),max_fold=split.max(),seed_sd=seed.std(),
                    min_seed=seed.min(),max_seed=seed.max(),positive_folds=int((split>0).sum()),
                    positive_seeds=int((seed>0).sum())))
    pd.DataFrame(report).to_csv(OUT/"variation.csv",index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(fold_scores.loc[160].round(4))


def replication(scores,who):
    a=scores[(scores.seed<=12003)&(scores.method!="teacher")].assign(design="A")
    b=pd.read_csv(OUT/"replication_scores.csv").query("width==8")
    score=pd.concat([a,b])
    subj=pd.concat([who[(who.seed<=12003)&(who.method!="teacher")].assign(design="A"),
                    pd.read_csv(OUT/"replication_subjects.csv").query("width==8")])
    assert len(score)==2*5*3*3*5*2 and len(subj)==2*21*3*3*5
    assert not subj.duplicated(["design","person","seed","method","epoch"]).any()
    # Both repetitions cover all participants. Each participant is held out once per repetition.
    assert subj.groupby(["design","person"]).fold.nunique().eq(1).all()
    assert subj.groupby(["design","person"]).n.nunique().eq(1).all()
    m=score.groupby(["design","method","epoch","part"])[["f1","acc","nll"]].mean()
    m.to_csv(OUT/"replication_means.csv")
    s=subj.groupby(["design","method","epoch","person"])[["f1","acc","nll"]].mean()
    s.to_csv(OUT/"replication_person_means.csv")
    # Weight people equally in this descriptive sensitivity. Folds/windows are separate views.
    z=s.unstack(level="method")
    effects=[]
    for (design,epoch),w in z.groupby(["design","epoch"]):
        for arm in ("rotate","kd"):
            for metric in ("f1","nll"):
                delta=w[metric][arm]-w[metric]["ce"]
                effects.append(dict(design=design,epoch=epoch,arm=arm,metric=metric,
                    delta=delta.mean(),median=delta.median(),positive=int((delta>0).sum()),
                    min_delta=delta.min(),max_delta=delta.max(),people=len(delta)))
    pd.DataFrame(effects).to_csv(OUT/"replication_effects.csv",index=False)
    print(m.xs((160,"val"),level=("epoch","part")).round(4))
    print(s.loc[(slice(None),slice(None),160,[14,16]),:].round(4))
    validate_replication()


def validate_replication():
    from scipy.special import logsumexp
    from sklearn.metrics import f1_score
    check=[]
    membership=pd.read_csv(OUT/"replication_people.csv")
    for design in ("A","B"):
        for path in (LOCAL/f"uci_{design}").glob("*/scores.csv"):
            records=pd.read_csv(path).query("part=='val'")
            with np.load(path.parent/"predictions.npz") as archive:
                y=archive["y"]
                group=membership[(membership.design==design)&(membership.fold==records.fold.iloc[0])]
                assert set(archive["people"])==set(group.person)
                for r in records.itertuples():
                    z=archive[str(r.epoch)].astype("f8")
                    nll=logsumexp(z,axis=1)-z[np.arange(len(y)),y]
                    f1=f1_score(y,z.argmax(axis=1),average="macro")
                    check.append(dict(design=design,fold=r.fold,seed=r.seed,epoch=r.epoch,method=r.method,
                                      nll_error=abs(nll.mean()-r.nll),f1_error=abs(f1-r.f1),
                                      max_nll=nll.max(),under_eps=int((nll>-np.log(np.finfo(float).eps)).sum())))
    df=pd.DataFrame(check)
    assert len(df)==315 and df.nll_error.max()<2e-6 and df.f1_error.max()<1e-12
    df.to_csv(OUT/"replication_checks.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--replication",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        scores=pd.read_csv(OUT/"scores.csv")
        subjects=pd.read_csv(OUT/"by_person.csv")
        if args.replication:
            replication(scores,subjects)
        else:
            pair_summary(scores,subjects)
