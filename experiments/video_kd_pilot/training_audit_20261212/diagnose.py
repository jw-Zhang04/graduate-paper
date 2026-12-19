"""Overfitting, seed variance, decision changes and residual errors on held-out groups."""
import argparse
from itertools import product

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from collect import METRICS, predictions, read_scores, metrics
from partitions import GRID, SEEDS
from regroup import OUT, read_corrected
from source_audit import RESULTS


def trajectory(root, table):
    cols = ["train_f1","train_auc","train_nll","train_acc",*METRICS,"raw_f1","raw_nll",
            "float_f1","float_nll","float_flips"]
    data = table.copy()
    data["gap_f1"] = data.train_f1 - data.f1
    data["gap_nll"] = data.nll - data.train_nll
    means = data.groupby(["arm","epoch"])[cols+["gap_f1","gap_nll"]].mean()
    means.to_csv(root/"learning_curve.csv")
    data = data.set_index(["scheme","fold","seed","arm","epoch"])
    out = []
    for e1,e2 in ((5,15),(10,30),(15,30),(20,30)):
        step = data.xs(e2,level="epoch")[cols]-data.xs(e1,level="epoch")[cols]
        for arm,g in step.groupby(level="arm"):
            gap = (g.train_nll<0)&(g.nll>0)
            out.append(dict(arm=arm,start=e1,end=e2,pairs=len(g),
                            train_nll_down=int((g.train_nll<0).sum()), val_nll_up=int((g.nll>0).sum()),
                            diverging_nll=int(gap.sum()),
                            train_f1_up_val_f1_down=int(((g.train_f1>0)&(g.f1<0)).sum()),
                            nll_diverges_and_f1_down=int((gap&(g.f1<0)).sum()),
                            **{c:g[c].mean() for c in cols}))
    pd.DataFrame(out).to_csv(root/"overfit_counts.csv",index=False)


def factors(root, frame):
    rows = []
    for epoch, blocks in frame.groupby("epoch"):
        a = blocks[blocks.arm=="ce"].set_index(["scheme","fold","seed"])
        b = blocks[blocks.arm=="kd"].set_index(["scheme","fold","seed"])
        for metric in ("f1","auc","acc","nll"):
            mat = pd.concat({"ce":a[metric],"kd":b[metric],"diff":b[metric]-a[metric]},axis=1)
            for name in mat:
                cells = mat[name].groupby(["scheme","seed"]).mean().unstack().to_numpy()
                center = cells-cells.mean()
                ss = (center**2).mean()
                s = (center.mean(1)**2).mean()
                r = (center.mean(0)**2).mean()
                rows.append(dict(epoch=epoch,metric=metric,method=name,
                    mean=cells.mean(), min_scheme=cells.mean(1).min(), max_scheme=cells.mean(1).max(),
                    seed_sd=cells.mean(0).std(ddof=1), scheme_sd=cells.mean(1).std(ddof=1),
                    cell_sd=cells.std(ddof=1), single_fold_sd=mat[name].std(),
                    avg_within_fold_seed_sd=mat[name].groupby(["scheme","fold"]).std().mean(),
                    scheme_ss_fraction=s/ss,seed_ss_fraction=r/ss,interaction_ss_fraction=1.-(s+r)/ss,
                    positive_scheme_seed=int((cells>0).sum()),n_scheme_seed=cells.size))
    pd.DataFrame(rows).to_csv(root/"variation.csv",index=False)


def decision_changes(root, d):
    pack = predictions(root,"primary")
    counts, samples = [], []
    label = d.label.to_numpy()
    for (s,f,seed,order,arm),(ids,m) in pack.items():
        if arm != "ce":
            continue
        ids2,z = pack[s,f,seed,order,"kd"]
        np.testing.assert_array_equal(ids,ids2)
        y = label[ids]
        for j,e in enumerate(GRID):
            ce,kd = m[j],z[j]
            grade0,grade1 = (ce>0)==y,(kd>0)==y
            good, bad = ~grade0&grade1,grade0&~grade1
            key = dict(scheme=s,fold=f,seed=seed,epoch=e)
            for c in (0,1):
                q = y==c
                counts.append(dict(**key,label=c,n=int(q.sum()),
                    ce_wrong=int((~grade0&q).sum()),kd_wrong=int((~grade1&q).sum()),
                    rescued=int((good&q).sum()),lost=int((bad&q).sum()),
                    both_wrong=int((~grade0&~grade1&q).sum()),
                    ce_sure_wrong=int(((expit(ce*(1-2*y))>=.9)&q).sum()),
                    kd_sure_wrong=int(((expit(kd*(1-2*y))>=.9)&q).sum()),
                    ce_confidence=expit(abs(ce[q])).mean(),kd_confidence=expit(abs(kd[q])).mean(),
                    ce_wrong_nll=np.logaddexp(0,ce[q&~grade0]*(1-2*y[q&~grade0])).sum(),
                    kd_wrong_nll=np.logaddexp(0,kd[q&~grade1]*(1-2*y[q&~grade1])).sum()))
            if e in (15,30):
                samples.append(pd.DataFrame(dict(**key,row=ids,ce_error=~grade0,kd_error=~grade1,
                                              rescued=good,lost=bad,ce_p=expit(ce),kd_p=expit(kd),
                                              ce_loss=np.logaddexp(0,ce*(1-2*y)),kd_loss=np.logaddexp(0,kd*(1-2*y)))))
    df = pd.DataFrame(counts)
    df.to_csv(root/"decisions.csv.gz",index=False)
    totals = ["n","ce_wrong","kd_wrong","rescued","lost","both_wrong","ce_sure_wrong","kd_sure_wrong",
              "ce_wrong_nll","kd_wrong_nll"]
    by_label = df.groupby(["epoch","label"])[totals].sum()
    assert (by_label.ce_wrong-by_label.kd_wrong==by_label.rescued-by_label.lost).all()
    by_label.to_csv(root/"error_counts.csv")
    shots = pd.concat(samples,ignore_index=True)
    assert shots.groupby(["epoch","row"]).size().eq(5*len(SEEDS)).all()
    cols = ["ce_error","kd_error","rescued","lost","ce_p","kd_p","ce_loss","kd_loss"]
    per_clip = shots.groupby(["epoch","row"])[cols].mean().reset_index()
    per_clip = per_clip.join(d[["clip","label","group","orig_group"]],on="row")
    per_clip["net_accuracy"] = per_clip.ce_error-per_clip.kd_error
    per_clip.to_csv(root/"clip_consistency.csv.gz",index=False)
    per_clip.groupby(["epoch","group","label"]).agg(n=("clip","size"),ce_error=("ce_error","mean"),
        kd_error=("kd_error","mean"),rescued=("rescued","mean"),lost=("lost","mean"),
        net_accuracy=("net_accuracy","mean"),ce_loss=("ce_loss","mean"),kd_loss=("kd_loss","mean")).to_csv(root/"group_cases.csv")
    print(by_label[["n","ce_wrong","kd_wrong","rescued","lost","ce_sure_wrong","kd_sure_wrong"]].tail(2))


def original_sensitivity(d):
    seq = pd.read_csv(OUT/"sampled_overlap.csv")
    pairs = seq[seq.crosses.str.contains("A")]
    affected = d["clip"].isin(set(pairs.a)|set(pairs.b))
    group = d.orig_group.isin(d.orig_group[affected])
    guard = d.groupby("group").fold.transform("nunique").gt(1)
    filters = dict(all=np.ones(len(d),bool), omit_strong_clips=~affected,
                   omit_strong_orig_groups=~group, omit_all_crossing_groups=~guard)
    rows = []
    for stage in ("replay","primary"):
        p = predictions(RESULTS,stage)
        for (s,f,seed,order,arm),(ids,m) in p.items():
            if s!="A" or arm not in ("ce","kd"):
                continue
            for rule,keep in filters.items():
                use = np.asarray(keep)[ids]
                y = d.label.to_numpy()[ids[use]]
                if len(np.unique(y))!=2:
                    continue
                stats = metrics(y,m[:,use])
                for j,e in enumerate(GRID):
                    rows.append(dict(stage=stage,scheme=s,fold=f,seed=seed,arm=arm,epoch=e,
                                     rule=rule,n=len(y),**{k:v[j] for k,v in stats.items()}))
    all_data = pd.DataFrame(rows)
    all_data.to_csv(RESULTS/"fixed_predictions_sensitivity.csv.gz",index=False)
    all_data.groupby(["stage","rule","arm","epoch"])[METRICS].mean().to_csv(RESULTS/"fixed_prediction_means.csv")


def main(corrected):
    root = OUT if corrected else RESULTS
    table = read_scores(root,"primary")
    assert len(table)==5*4*len(SEEDS)*2*len(GRID)
    d,_=read_corrected()
    trajectory(root,table)
    factors(root,table)
    decision_changes(root,d)
    if not corrected:
        original_sensitivity(d)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--corrected",action="store_true")
    with threadpool_limits(limits=1):
        main(parser.parse_args().corrected)
