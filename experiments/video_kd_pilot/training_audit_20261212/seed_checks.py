"""How much does a different seed change decisions versus changing only supervision?"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from collect import predictions, metrics
from partitions import SEEDS, GRID, split_indices
from regroup import OUT, SCHEMES, read_corrected


def pooled_margin(m, n):
    # Equal arithmetic mean of probabilities. Compute both logs, including extreme logits.
    ix = list(combinations(range(len(m)),n))
    p = -np.logaddexp(0.,-m)
    q = -np.logaddexp(0.,m)
    return logsumexp(p[ix],axis=1)-logsumexp(q[ix],axis=1)


def main():
    d,table = read_corrected()
    runs = predictions(OUT,"primary")
    teachers = pd.read_csv(OUT/"teacher_validation.csv.gz")
    votes,pairs,scores = [],[],[]
    a,b = np.triu_indices(len(SEEDS),1)
    for s in SCHEMES:
        for f in range(4):
            _,va = split_indices(d,table,s,f)
            t = teachers[(teachers.scheme==s)&(teachers.fold==f)]
            np.testing.assert_array_equal(t.row,va)
            y = d.label.to_numpy()[va]
            for epoch in (15,30):
                key = dict(scheme=s,fold=f,epoch=epoch)
                pred = {}
                for arm in ("ce","kd"):
                    cells = [runs[s,f,k,k,arm] for k in SEEDS]
                    assert all(np.array_equal(ids,va) for ids,_ in cells)
                    m = np.stack([v[GRID.index(epoch)] for _,v in cells])
                    pred[arm] = m>0
                    for n in (1,3,12):
                        u = m if n==1 else pooled_margin(m,n)
                        if n>1:
                            from scipy.special import expit
                            np.testing.assert_allclose(expit(u[0]),expit(m[:n]).mean(0),atol=1e-14,rtol=0)
                        scores.append(dict(**key,arm=arm,k=n,combinations=len(u),
                                           **{k:v.mean() for k,v in metrics(y,u).items()}))
                c,k = pred["ce"],pred["kd"]
                stats = (("ce_kd_same_seed",c,k),("ce_ce_other_seed",c[a],c[b]),
                         ("kd_kd_other_seed",k[a],k[b]),
                         ("ce_kd_other_seed",c[np.r_[a,b]],k[np.r_[b,a]]))
                for test,v,w in stats:
                    pairs.append(dict(**key,pair=test,n=(v!=w).size,counts=(v!=w).sum(),
                                      fraction=(v!=w).mean()))
                votes.append(pd.DataFrame(dict(**key,row=va,ce_correct=(c==y).sum(0),
                                    kd_correct=(k==y).sum(0),teacher_correct=t.teacher_correct.to_numpy().astype(int))))
    report = pd.DataFrame(pairs)
    report.to_csv(OUT/"seed_disagreement.csv",index=False)
    frac = report.groupby(["epoch","pair"]).agg(mean_fold=("fraction","mean"),comparisons=("n","sum"),changed=("counts","sum"))
    frac["pooled"] = frac.changed/frac.comparisons
    frac.to_csv(OUT/"seed_disagreement_means.csv")
    print(frac.loc[30].round(6).to_string())
    votes = pd.concat(votes)
    assert votes.groupby(["epoch","row"]).size().eq(5).all()
    sums = votes.groupby(["epoch","row"])[["ce_correct","kd_correct","teacher_correct"]].sum().reset_index()
    sums = sums.join(d[["clip","label","group"]],on="row")
    sums["both_always_wrong"] = (sums.ce_correct+sums.kd_correct)==0
    sums["both_always_correct"] = (sums.ce_correct+sums.kd_correct)==120
    sums.to_csv(OUT/"consensus_clips.csv.gz",index=False)
    prior = pd.read_csv(OUT/"clip_consistency.csv.gz").sort_values(["epoch","row"])
    for arm in ("ce","kd"):
        np.testing.assert_allclose(sums[arm+"_correct"],60*(1-prior[arm+"_error"]),atol=1e-12,rtol=0)
    for epoch,group in sums.groupby("epoch"):
        print(epoch,"all wrong",group.both_always_wrong.sum(),"including teacher always right",
              (group.both_always_wrong & group.teacher_correct.eq(5)).sum(),
              "all right",group.both_always_correct.sum(),
              "KD more / same / fewer", (group.kd_correct>group.ce_correct).sum(),
              (group.kd_correct==group.ce_correct).sum(),(group.kd_correct<group.ce_correct).sum())
    details = pd.DataFrame(scores)
    details.to_csv(OUT/"probability_average.csv",index=False)
    fields = ["f1","auc","acc","nll","brier"]
    means = details.groupby(["epoch","arm","k"])[fields].mean()
    prior = pd.read_csv(OUT/"learning_curve.csv").set_index(["epoch","arm"])
    one = means.xs(1,level="k")
    np.testing.assert_allclose(one,prior.loc[one.index,fields],atol=1e-11,rtol=0)
    means.to_csv(OUT/"probability_average_means.csv")
    print(means.loc[30].round(5).to_string())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
