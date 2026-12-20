"""Independent logit-based check of 9b2d8d0. The optional review archive is read as data."""
import sys
from zipfile import ZipFile

from measure import ROOT,OUT,measure
sys.path.insert(0,str(ROOT/"phase2"))
from mechanism import read_models, SEEDS
from train import make_targets
import numpy as np
import pandas as pd

REAL = ROOT/"phase3/results"
REVIEW = ROOT.parents[1]/"archives/KD_review_9b2d8d0/KD_review_9b2d8d0.zip"


def models(ds):
    if ds!="REALDISP":
        old,new = ROOT/"phase1/results"/ds,ROOT/"phase2/results"/ds
        all_rows = pd.read_csv(old/"index.csv")
        people = all_rows[all_rows["eval"]].reset_index(drop=True)
        training = all_rows[~all_rows["eval"]].reset_index(drop=True)
        for tag in ("tree","deep"):
            z,q = read_models(tag,old,new,people)
            targets = old/"targets.npz" if tag=="tree" else new/"teachers.npz"
            yield tag,people,z[:,:,1].astype(float),q.astype(float),training,targets
    else:
        d = pd.read_csv(REAL/"index.csv")
        for tag in ("tree","deep"):
            with np.load(REAL/tag/"predictions.npz") as a, np.load(REAL/tag/"teachers.npz") as b:
                np.testing.assert_array_equal(a["seeds"],SEEDS)
                methods = list(a["methods"])
                ep = list(a["endpoints"]).index("30")
                columns = [methods.index(m) for m in ("D","H","E")]
                yield tag,d,a["logits"][:,:,ep][:,columns].astype(float),b["reference"],d,REAL/tag/"teachers.npz"


def target_shares(ds,tag,d,path):
    """Project both contrasts onto person x label means. One row per outer fit."""
    with np.load(path) as a:
        for h in sorted(d.fold.unique()):
            fit = d[d.fold!=h]
            y,u = fit.y.to_numpy(),fit.person.to_numpy()
            q = a[f"e_{h}"]
            assert len(y)==len(q)
            targets,_ = make_targets(y,u,q,np.random.default_rng(0))
            row = dict(dataset=ds,teacher=tag,fold=h,windows=len(y))
            for base in ("D","H"):
                x = q-targets[base]
                group = pd.DataFrame(x).groupby([u,y]).transform("mean").to_numpy()
                total = (x*x).sum()
                between = (group*group).sum()
                np.testing.assert_allclose(total,between+np.square(x-group).sum(),atol=1e-12)
                row[f"E{base}_group_share"] = between/total
            yield row


def paired_models(ds,tag,d,z,refs):
    other = "deep" if tag=="tree" else "tree"
    for person,g in d.groupby("person"):
        y = g.y.to_numpy()
        logits = z[:,:,g.index]
        metrics = measure(logits,refs[tag][g.index],y,2,refs[other][g.index])
        correct = logits.argmax(-1)==y
        for j,base in enumerate(("D","H")):
            for i,seed in enumerate(SEEDS):
                e,b = correct[i,2],correct[i,j]
                yield dict(dataset=ds,teacher=tag,person=person,fold=g.fold.iat[0],seed_index=i,
                           seed=seed,contrast="E-"+base,windows=len(g),fixed=(e&~b).sum(),
                           lost=(~e&b).sum(),**{k:v[i,2]-v[i,j] for k,v in metrics.items()})


def check_attachment(pairs,shares):
    keys = ["dataset","teacher","contrast","person","fold","seed_index"]
    metrics = ["F1","NLL","supported_F1","matched_conditional_cos","other_conditional_cos",
               "matched_conditional_sq","rival_hit","rival_excess_hit"]
    with ZipFile(REVIEW) as src:
        old = pd.read_csv(src.open("results/imu_differences.csv"))
        original = pd.read_csv(src.open("results/target_decomposition.csv"))
    def same(x,y,index,cols):
        left,right = [g.set_index(index,verify_integrity=True)[cols].sort_index() for g in (x,y)]
        pd.testing.assert_index_equal(left.index,right.index)
        np.testing.assert_allclose(left,right,atol=1e-10,rtol=0)
        print(len(left), "matched, max error", np.abs((left-right).values).max())
    same(pairs,old,keys,metrics)
    same(shares[shares.dataset=="REALDISP"],original.drop_duplicates(["teacher","fold"]),
         ["teacher","fold"],["ED_group_share","EH_group_share"])


def summary(pairs):
    fields = ["F1","matched_conditional_cos","other_conditional_cos","matched_conditional_sq",
              "rival_hit","rival_excess_hit","supported_F1"]
    rows = []
    for (ds,tag,contrast),g in pairs.groupby(["dataset","teacher","contrast"]):
        per = g.groupby("person")[fields].mean()
        by_seed = g.groupby("seed").F1.mean()
        closer = per.matched_conditional_cos>0
        rows.append(dict(dataset=ds,teacher=tag,contrast=contrast,n=len(per),**per.mean().to_dict(),
                         closer=closer.sum(),both_up=(closer&(per.F1>0)).sum(),
                         closer_F1_down=(closer&(per.F1<0)).sum(),F1_down=(per.F1<0).sum(),
                         seeds_down=(by_seed<0).sum(),fixed=g.fixed.sum(),lost=g.lost.sum()))
    return pd.DataFrame(rows)


def intervals(pairs):
    # Match review draws. Resample people and seeds as crossed units, never windows.
    records = []
    value = "matched_conditional_cos"
    for (ds,contrast),g in pairs.groupby(["dataset","contrast"]):
        n = g.person.nunique()
        rng = np.random.default_rng(1357)
        draw = rng.integers(n,size=(20000,n))
        w = rng.multinomial(len(SEEDS),[1/len(SEEDS)]*len(SEEDS),20000)/len(SEEDS)
        def record(tag,key,x):
            resampled = x[draw].mean(1)
            lo,hi = np.quantile(resampled.mean(1),[.025,.975])
            a,b = np.quantile((resampled*w).sum(1),[.025,.975])
            records.append(dict(dataset=ds,contrast=contrast,teacher=tag,metric=key,
                                mean=x.mean(),lo=lo,hi=hi,joint_lo=a,joint_hi=b))
        interaction = np.zeros((n,len(SEEDS)))
        for teacher,data in g.groupby("teacher"):
            for key in ["F1",value,"rival_hit","rival_excess_hit"]:
                record(teacher,key,data.pivot(index="person",columns="seed",values=key).to_numpy())
            gap = data[value]-data.other_conditional_cos
            specific = data.assign(gap=gap).pivot(index="person",columns="seed",values="gap")
            record(teacher,"conditional_specificity",specific.to_numpy())
            interaction += specific.to_numpy()
        record("interaction","conditional_specificity",interaction)
    return pd.DataFrame(records)


def main():
    OUT.mkdir(exist_ok=True)
    all_pairs,targets = [],[]
    for ds in ("USC","MOT","REALDISP"):
        groups = list(models(ds))
        refs = {tag:2*np.log(q) for tag,_,_,q,_,_ in groups}
        for tag,test,z,_,train,path in groups:
            all_pairs.extend(paired_models(ds,tag,test,z,refs))
            targets.extend(target_shares(ds,tag,train,path))
    pairs,shares = pd.DataFrame(all_pairs),pd.DataFrame(targets)
    assert len(pairs)==55*2*6*2 and len(shares)==2*(7+6+6)
    if REVIEW.exists():
        check_attachment(pairs,shares)
    table = summary(pairs)
    intervals(pairs).to_csv(OUT/"har_intervals.csv",index=False)
    h = pairs[pairs.contrast=="E-H"].groupby(["dataset","person","teacher"]).F1.mean().unstack()
    h["teacher_average"] = h.mean(axis=1)
    h["both_down"] = (h.tree<0)&(h.deep<0)
    h["both_up"] = (h.tree>0)&(h.deep>0)
    h.to_csv(OUT/"directions.csv")
    pairs.to_csv(OUT/"har_pairs.csv",index=False)
    shares.to_csv(OUT/"training_groups.csv",index=False)
    table.to_csv(OUT/"har_summary.csv",index=False)
    print(table.round(5).to_string(index=False))
    print(shares.groupby(["dataset","teacher"])[["ED_group_share","EH_group_share"]].mean())
    print(h.groupby(level=0).agg({"both_up":"sum","both_down":"sum","teacher_average":lambda g:(g<0).sum()}))


if __name__=="__main__":
    main()
