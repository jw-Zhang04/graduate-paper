"""Offline curves for paired RLVS students. Do not pool clips or average logits."""
import json

import numpy as np
import pandas as pd

from assignment_results import assignment_rows, shared_rows
from collect import read_scores
from partitions import SEEDS
from regroup import OUT
from source_audit import ROOT

KEYS = ["scheme","fold","seed","epoch","arm"]
FIELDS = ["train_f1","f1","train_nll","nll","train_acc","acc","train_auc","auc"]
LABELS = {"ce":"硬标签 CE","kd":"本片分数","loo":"留组教师","shuffle":"同类换分",
          "tier":"同档换分","mean":"同档均值","classmean":"同类均值","low":"低档精确","high":"高档精确",
          "quarter":"均分 25/75","matched":"等幅换分","shared0":"类别共享表","shared1":"一位分档"}


def serial(scores, left, right, note, interval=None):
    frame = scores[scores.arm.isin([left,right])].copy()
    assert not frame.duplicated(KEYS).any()
    assert frame.groupby(KEYS[:-1]).size().eq(2).all()
    assert np.isfinite(frame[FIELDS]).all().all()
    by = ["scheme","seed","epoch","arm"]
    counts = frame.groupby(by).size()
    assert counts.eq(4).all() and len(counts)==np.prod([frame[k].nunique() for k in by])
    cell = frame.groupby(by)[FIELDS].mean().reset_index()
    cell["fold"] = 4
    names = [LABELS[left],LABELS[right]]
    out = dict(title=names[1]+" 对 "+names[0], names=names, arms=[left,right],
               note=note, rows=cell[KEYS+FIELDS].round(11).values.tolist())
    if interval:
        ci = pd.read_csv(OUT/interval)
        ci = ci[(ci.rule=="groups_seeds") & (ci.contrast==right+"-"+left)].set_index("metric")
        for metric in ("f1","auc"):
            means = cell[cell.epoch==30].groupby("arm")[metric].mean()
            np.testing.assert_allclose(means[right]-means[left],ci.loc[metric,"estimate"],atol=1e-9)
        out["joint"] = {i:ci.loc[m,["low","high"]].tolist() for i,m in ((0,"f1"),(3,"auc"))}
    return out


def build():
    main = read_scores(OUT,"primary")
    mechanism = read_scores(OUT,"mechanism")
    path = assignment_rows(main, mechanism)
    shared = shared_rows(main)
    loo = pd.concat([main,mechanism[mechanism.arm=="loo"],read_scores(OUT,"loo_more")])
    pro = read_scores(OUT,"pro")
    pro.loc[pro.arm.str.startswith("matched"),"arm"] = "matched"
    same = pd.concat([main[main.seed.isin(SEEDS[:6])],mechanism,read_scores(OUT,"hybrid"),pro])
    datasets = [
        serial(main,"ce","kd","12 个种子。固定轻量学生，比较真实类别监督和逐片蒸馏。","joint_primary.csv"),
        serial(shared,"shared0","shared1","12 个种子。类别共享表不含逐片索引。一位分档给每片一个高低档标记，同类同档共用一对视图分数。"),
        serial(shared,"shared1","kd","12 个种子。比较一位标记加共享表与逐片精确分数。共享表包含本片，同档内所有片收到相同数值。"),
        serial(path,"shuffle","kd","12 个种子。同类分数总量不变。前六个种子轮用三张换分表，后六个种子每折各自抽表。"),
        serial(path,"shuffle","classmean","12 个种子。比较固定用同类另一片的分数与用所有同类其他片的平均概率。"),
        serial(path,"classmean","mean","12 个种子。把同类平均细分到同类同置信档，两种均值都排除本片。"),
        serial(path,"mean","kd","12 个种子。本片精确分数与排除本片后的同档均值比较，档内各片的目标略有不同。"),
        serial(path,"classmean","kd","12 个种子。本片分数比同类其他片的均值好多少？"),
        serial(same,"shuffle","tier","6 个种子。两种方法都交换分数，同档条件只在同类同置信档内交换。"),
        serial(same,"tier","kd","6 个种子。知道高低档后，使用本片精确分数还能改善多少？"),
        serial(same,"matched","tier","6 个种子。两种交换匹配平均绝对变化与均方根变化，等幅组允许跨档。"),
        serial(same,"shuffle","matched","6 个种子。同样多的短片跨档换分，等幅组把总体换分幅度限制到接近同档交换。"),
        serial(same,"high","low","6 个种子。只给一档本片分数，另一档使用同类同档其他片的均值。"),
        serial(same,"mean","quarter","6 个种子。用同类同档其他片的均值，比较两种分档比例。"),
        serial(loo,"ce","loo","12 个种子。给训练片打分前，教师分类头排除它所在的整个素材组。","joint_loo_more.csv")]
    template = (ROOT/"report.html.in").read_text(encoding="utf-8")
    data = json.dumps(datasets,separators=(",",":"),ensure_ascii=False,allow_nan=False)
    assert template.count("__AUDIT_DATA__")==1
    output = ROOT/"training-report.html"
    output.write_text(template.replace("__AUDIT_DATA__",data),encoding="utf-8")
    print(output,output.stat().st_size,flush=True)


if __name__=="__main__":
    build()
