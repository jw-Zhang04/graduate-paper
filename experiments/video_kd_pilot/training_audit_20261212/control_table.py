"""Publish comparable six-seed means for the teacher-target experiments."""
import pandas as pd
from threadpoolctl import threadpool_limits

from collect import read_scores, METRICS
from partitions import SEEDS
from regroup import OUT
from source_audit import RESULTS

KEYS=["scheme","fold","seed","epoch"]
MEASURES=["train_f1","train_auc","train_nll","train_acc",*METRICS]


def control(root):
    original=read_scores(root,"primary")
    original=original[original.seed.isin(SEEDS[:6])]
    data=[original]
    names=["mechanism","hybrid"]
    if root==OUT:
        names.append("pro")
    for stage in names:
        sample=read_scores(root,stage)
        assert sample.seed.isin(SEEDS[:6]).all()
        if stage=="pro":
            sample.loc[sample.arm.str.startswith("matched"),"arm"]="matched"
        data.append(sample)
    all_scores=pd.concat(data,ignore_index=True)
    assert not all_scores.duplicated(["stage","arm",*KEYS]).any()
    assert all_scores.groupby(["stage","arm","epoch"]).size().eq(120).all()
    means=all_scores.groupby(["stage","arm","epoch"])[MEASURES].mean()
    means.to_csv(root/"six_seed_means.csv")
    index=["stage","arm","scheme","fold","seed"]
    frame=all_scores.set_index(index+["epoch"])
    a,b=[frame.xs(epoch,level="epoch")[MEASURES] for epoch in (15,30)]
    delta=b-a
    delta["nll_diverges"]=(delta.train_nll<0)&(delta.nll>0)
    delta["f1_diverges"]=(delta.train_f1>0)&(delta.f1<0)
    summary=delta.groupby(level=["stage","arm"])[MEASURES].mean()
    for key in ("nll_diverges","f1_diverges"):
        summary[key]=delta.groupby(level=["stage","arm"])[key].sum()
    summary.to_csv(root/"six_seed_changes.csv")
    print(root.name,means.xs(30,level="epoch")[["train_f1","f1","auc","nll"]].round(5).to_string())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        for root in (RESULTS,OUT):
            control(root)
