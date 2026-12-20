"""Plot the same E-H intervention without pooling tasks or comparing cosine scales."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

here = Path(__file__).resolve().parent
har = pd.read_csv(here/"results/har_pairs.csv")
images = pd.read_csv(here/"results/image_pairs.csv").assign(teacher="network")
effects = pd.concat([har,images]).query("contrast=='E-H'").groupby(
    ["dataset","teacher","seed"])[["F1","matched_conditional_cos"]].mean()
names = {"USC":"USC-HAD", "MOT":"MotionSense", "REALDISP":"REALDISP",
         "cifar10":"CIFAR-10", "mnist":"MNIST", "mnist_matched":"MNIST"}
rows = [(d,t,label) for t,label in [("tree","树教师"),("deep","深度教师")]
        for d in ("USC","MOT","REALDISP")]
rows += [("cifar10","network","教程"),("mnist","network","T=20"),
         ("mnist_matched","network","T=2")]
assert set(effects.index.droplevel("seed"))=={(d,t) for d,t,_ in rows}
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False})
ink,grey,teal,rust = "#142e42","#506779","#007563","#b5442c"
fig = plt.figure(figsize=(11.1,6.55),dpi=150)
ax = fig.add_axes([.04,.19,.92,.605])
ax.set(xlim=(0,1),ylim=(8.6,-.6))
ax.axis("off")
def write(x,y,label,c=ink,size=11,align="left",bold=False):
    ax.text(x,y,label,color=c,fontsize=size,va="center",ha=align,
            weight="bold" if bold else "normal")
write(0,-2.35,"学生对其他类别的判断更像教师，分类收益因任务而异",size=18,bold=True)
write(0,-1.56,"固定每个样本的真类概率，用教师逐样本分配替换同类共享比例（E − H）。正值表示完整分数更高。",grey,10.5)
zero,scale = .632,.187
for x,label,alignment in [(0,"数据集","left"),(.166,"条件","left"),(.338,"条件余弦差","center"),
                          (.565,"宏 F1 均值差（点）","center"),(.814,"差值","center"),(.945,"F1 上升种子","center")]:
    write(x,-.84,label,grey,10.2,alignment,True)
for i in (0,3,6):
    ax.axhspan(i-.46,i+2.46,color="#f0f5f8" if i!=3 else "#f8fafb",lw=0)
for tick in (-1,-.5,0,.5):
    x = zero+tick*scale
    ax.vlines(x,-.46,8.46,color="#93a6b2" if tick==0 else "#dae3e9",lw=1)
    write(x,8.8,f"{tick:+g}" if tick else "0",grey,9,"center")
for i,(ds,t,subtitle) in enumerate(rows):
    s = effects.loc[ds,t]
    m = s.F1.mean()
    assert len(s)==(3 if t=="network" else 6) and -1.5<m<.6
    color = teal if m>0 else rust
    write(.01,i,names[ds],bold=True)
    write(.166,i,subtitle,grey)
    write(.338,i,f"{s.matched_conditional_cos.mean():+.4f}",ink,11,"center")
    ax.barh(i,m*scale,.38,left=zero,color=color,zorder=3)
    write(.814,i,f"{m:+.3f}",color,11.5,"center",True)
    write(.945,i,f"{(s.F1>0).sum()} / {len(s)}",ink,11,"center")
write(0,9.52,"前六行来自三个惯性活动识别库，按未见受试者等权。图像实验用官方测试集，两个 MNIST 条件复用相同图片和教师。",grey,9.4)
write(0,10.08,"MNIST 两行的软损失权重依次为 0.9 和 0.5。条件余弦受温度和中心化分组影响，跨任务只比较方向。",grey,9.4)
fig.savefig(here/"scope.png",facecolor="white")
