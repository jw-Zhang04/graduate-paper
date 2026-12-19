"""Participant-level uncertainty and influence in the second natural recording batch."""
from figures import (HERE, plt, np, pd, axes, canvas, note, emit, signed, _config, INK,
                     SLATE, GRAY, GRID, SEA, COPPER, VIOLET)

SOURCE = HERE/"transfer"


def load_csv(name):
    return pd.read_csv(SOURCE/(name+".csv"))


def forest(fig, box, title, data, labels, color, limits, ticks, unit, gap):
    ax = axes(fig, box, title)
    n = len(data)
    y = np.arange(n-1,-1,-1)
    ax.set_axisbelow(True)
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.set_ylim(-.55,n-.45)
    ax.set_yticks(y,labels)
    ax.grid(axis="x",lw=.8,color=GRID)
    ax.axvline(0,color=SLATE,lw=1.1)
    ax.set_xlabel(unit,color=SLATE,labelpad=6)
    for j,(idx,row) in enumerate(data.iterrows()):
        x = row["point"]
        a,b=row["simultaneous_low"],row["simultaneous_high"]
        assert a<x<b and a>=limits[0] and b<limits[-1]
        ax.plot([a,b],[y[j]]*2,color=color[j],lw=2)
        ax.plot([a,b],[y[j]]*2,ls="none",marker="|",color=color[j],ms=9)
        ax.scatter(x,y[j],marker=("o" if j%2==0 else "s"),color=color[j],s=65,zorder=4)
        ax.text(b+gap,y[j],signed(x),ha="left",va="center",color=INK,fontsize=10,fontweight="bold")
    return ax


def main():
    fig = canvas("训练学到了什么？从真实标签到个人历史",
                 "ExtraSensory  ·  新增自然录制  /  128 棵树，40 个配对种子  /  A–C 的横线为各自一组比较的 95% 同时范围",
                 size=(15,9.8))
    a = load_csv("contrasts").set_index(["regime","second"])
    b = load_csv("context_effects").query("primary==1").set_index(["regime","method"])
    c = load_csv("matched_effects").query("sample=='both' and metric=='accuracy' and method=='common_g'")
    d = load_csv("matched_delete").query("method=='common_g'").sort_values("seen_minus_new")
    assert len(d)==31
    np.testing.assert_allclose(d.seen_minus_new.mean(),c.point.iloc[-1])
    tests=("full","held_person")
    a=a.loc[[(r,m) for m in ("shuffle","native") for r in tests]].rename(columns={"delta":"point"})
    b=b.loc[[(r,m) for m in ("common_g","no_lat_minus_motion") for r in tests]].rename(columns={"delta":"point"})
    forest(fig,[.135,.594,.311,.201],"A    全部 49 人  ·  412 段",a,
           ["已知人  g − 置换","留人  g − 置换","已知人  g − 原尺度","留人  g − 原尺度"],
           [SEA,SEA,VIOLET,VIOLET],(-5,21),[-5,0,5,10,15,20],"宏 F1 差，百分点",.65)
    forest(fig,[.627,.594,.318,.201],"B    同一主动作下有多种情境的 27 人  ·  180 段",b,
           ["已知人  完整输入","留人  完整输入","已知人  加声音增量","留人  加声音增量"],
           [SEA,SEA,VIOLET,VIOLET],(-7,25),[-5,0,5,10,15,20,25],"真实标签减情境置换的正确率差，百分点",.72)
    note(fig,.046,.494,"A 只在本人内部打乱训练标签，测试按真实标签计分。")
    note(fig,.529,.494,"B 还保持每段训练主动作不变。加声音增量对比无纬度双路与仅动作。")
    forest(fig,[.135,.196,.311,.197],"C    换入本人训练资料的 31 人  ·  282 段",c,
           ["已有组合","新组合","两项变化之差"],[SEA,COPPER,VIOLET],
           (-15,31),[-10,0,10,20,30],"有本人减无本人的正确率变化，百分点",1.15)
    ax = axes(fig,[.627,.196,.318,.197],"D    每个人的两项变化之差")
    x=np.arange(1,len(d)+1)
    y=d.seen_minus_new.to_numpy()
    ax.set_xlim(.2,34)
    ax.set_ylim(-17,125)
    ax.set_xticks([1,5,10,15,20,25,31])
    ax.set_yticks([0,25,50,75,100])
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=GRID,lw=.8)
    ax.axhline(0,color=SLATE,lw=.9)
    ax.bar(x,y,width=.70,color=[COPPER if v<0 else VIOLET for v in y])
    ax.axhline(y.mean(),color=SEA,ls="--",lw=1.3)
    ax.text(1.2,21,"均值 "+signed(y.mean()),color=SEA,ha="left",va="bottom",fontsize=10)
    for k,dx,dy,align in [(-1,1.1,6,"left"),(-2,-1.5,1,"right"),(-3,-1.5,1,"right")]:
        ax.text(x[k]+dx,y[k]+dy,str(d.person.iloc[k])+" 号",fontsize=10,va="bottom",ha=align,color=INK)
    ax.set_xlabel("按个人差值从低到高排序",color=SLATE,labelpad=6)
    ax.set_ylabel("百分点",labelpad=8,color=SLATE)
    note(fig,.046,.096,"C、D 对人等权，固定训练量与每行标签。差值为已有组合的改善减新组合的改善。20 人为正，9 人为负，2 人持平。")
    note(fig,.046,.057,"各图分别使用 2,000 次按人配对重抽，固定已拟合模型。B、C 的人群有交集，窗口数和种子数均不增加受测人数。")
    emit(fig,"transfer")


if __name__=="__main__":
    try:
        main()
    finally:
        _config.cleanup()
