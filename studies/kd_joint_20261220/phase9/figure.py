"""Paired effects, primary fixed-budget endpoints only."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

base = Path(__file__).resolve().parent
ink,gray,teal,red = "#163146","#476278","#006C65","#A14424"
order = ["UTD/CNN","UTD/GRU","MOT/CNN","MOT/GRU"]
data = [pd.read_csv(base/"results"/tag/"summary.csv",dtype={"endpoint":str}).query("endpoint=='30'").set_index(
        ["metric","contrast"]) for tag in order]
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"pdf.fonttype":42})
fig = plt.figure(figsize=(13.2,5.95),dpi=140)

def note(x,y,label,fs=10,color=ink,bold=False):
    fig.text(x,y,label,va="center",fontsize=fs,color=color,weight="bold" if bold else "normal")

note(.035,.926,"按真实人员分组后，学生更少追随固定偏好，跨人分类收益随设置变化",17,ink,True)
note(.035,.849,"同一六轴树教师指导两种三轴学生，均训练 30 轮。每个数据集内两种学生使用同一批人、同一组试次和六个配对种子。",10.6,gray)
note(.035,.72,"数据与学生",11,ink,True)
for j,name in enumerate(["UTD-MHAD  ·  CNN","UTD-MHAD  ·  GRU","MotionSense  ·  CNN","MotionSense  ·  GRU"]):
    y = .236+.411*(3.5-j)/4
    note(.035,y+.014,name,10,ink,True)
    note(.035,y-.022,"外部检验，8 人" if j<2 else "原开发库，24 人",9.1,gray)
    if j==1:
        fig.add_artist(plt.Line2D([.034,.969],[.441,.441],color="#dee7ed",lw=.8,zorder=-2))
for i,(metric,contrast,title,unit) in enumerate([
        ("seen","Pm-Rm","熟悉人员的新录制","真实组减匹配随机组，响应差 × 1,000"),
        ("seen-unseen","Pm-Rm","更换模型后，抑制是否减弱？","熟悉减未见，响应差的变化 × 1,000"),
        ("F1","Pm-Rm","未见人员分类","真实组减匹配随机组，宏 F1 点差")]):
    left = .222+.256*i
    note(left,.742,title,11,ink,True)
    note(left,.69,unit,9.1,gray)
    ax = fig.add_axes([left,.236,.223,.411])
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(length=0,labelcolor=gray,labelsize=9,pad=7)
    ax.set_ylim(-.5,3.5)
    ax.set_xlim((-10,1) if i<2 else (-2.25,2.5))
    ax.set_xticks([-10,-8,-6,-4,-2,0] if i<2 else [-2,-1,0,1,2])
    ax.axvline(0,ls="--",lw=.95,color="#7994a8")
    for j,frame in enumerate(data):
        row = frame.loc[metric,contrast]
        m,lo,hi = row[["mean","low","high"]].to_numpy(dtype=float)*(1000 if i<2 else 1)
        y = 3-j
        c = teal if i<2 else red
        ax.hlines(y,lo,hi,color=c,lw=2)
        ax.scatter(m,y,s=45,zorder=3,color=c)
        ax.text(m,y+.16,f"{m:+.2f}",ha="center",fontsize=9.5,color=c,weight="bold",
                bbox=dict(facecolor="white",edgecolor="none",pad=0.6))
note(.035,.105,"左栏负值表示真实分组减少了沿教师偏好方向的加分。中栏负值表示这种作用在学生训练见过该人时更强。右栏正值表示分类改善。",10.2)
note(.035,.05,"匹配项为相对完整教师目标的平均 KL。横线为按人员和配对种子重抽的 95% 描述区间。复录均未参与拟合，外折之间的训练集有重叠。",9.5,gray)
for ext in ("png","pdf"):
    fig.savefig(base/("transfer."+ext))
