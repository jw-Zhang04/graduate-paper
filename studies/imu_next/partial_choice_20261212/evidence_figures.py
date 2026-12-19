"""Static cross-source and audit figures from saved experimental tables."""
from figures import (HERE, plt, np, pd, axes, canvas, note, emit, signed, _config, INK,
                     SLATE, GRAY, GRID, SEA, COPPER, VIOLET)

D = HERE/"diagnostics"


def crossed():
    data = pd.read_csv(D/"crossed_cells.csv").query("mode=='trees128' and metric=='macro_f1'")
    contrast = pd.read_csv(D/"crossed_contrasts.csv").query("mode=='trees128'").set_index(["metric","contrast"])
    fig = canvas("固定动作后，训练录制的声音如何改变两法分差？",
                 "ExtraSensory  ·  50 人，582 段开发录制  /  128 棵树，40 对种子  /  分差为原尺度减统一 g",
                 size=(14,8.5))
    for i, (m, heading) in enumerate([("A","A    动作所在录制的中窗进了训练"),
                                      ("B","B    动作所在录制完全没进训练")]):
        ax = axes(fig,[.082+i*.486,.533,.368,.272],heading)
        ax.set_ylim(-8.5,12)
        ax.set_xlim(-8,97)
        ax.set_xticks([0,36,52,83])
        ax.set_yticks([-6,-3,0,3,6,9,12])
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=GRID,lw=.65)
        ax.axhline(0,color=SLATE,lw=.9)
        ax.set_xlabel("声音与供体录制中窗共用的帧数",color=SLATE,labelpad=6)
        for s,clr,symbol,style in [("A",COPPER,"o","-"),("B",SEA,"s","--")]:
            z = data[(data.cell==m+s)&(data.h<=83)].sort_values("h")
            ax.plot(z.h,z.gap,color=clr,marker=symbol,lw=2,ls=style,ms=7)
            ax.text(87,z.gap.iloc[-1],signed(z.gap.iloc[-1]),ha="left",va="center",
                    color=clr,fontweight="bold",fontsize=10,bbox=dict(facecolor="white",edgecolor="none",pad=1.2))
            ax.annotate(signed(z.gap.iloc[0]),(0,z.gap.iloc[0]),xytext=(0,9 if s=="A" else -17),
                        textcoords="offset points",ha="center",color=clr,fontsize=10,
                        bbox=dict(facecolor="white",edgecolor="none",pad=1.2))
    fig.text(.023,.67,"宏 F1 分差（点）",color=SLATE,rotation=90,va="center",ha="center",fontsize=11)
    dot = [plt.Line2D([],[],color=c,marker=m,lw=2,ls=ls) for c,m,ls in
           [(COPPER,"o","-"),(SEA,"s","--")]]
    fig.legend(dot,["来自训练录制的声音","来自未见录制的声音"],frameon=False,loc="center",
               bbox_to_anchor=(.5,.416),ncol=2,fontsize=11,labelcolor=INK)
    ax=axes(fig,[.165,.138,.766,.168],"C    相同位置移动时，两种声音来源造成的分差变化相差多少？")
    ax.set_xlim(-7.1,11.8)
    ax.set_xticks([-6,-4,-2,0,2,4,6,8,10])
    ax.set_yticks([2,1,0],["动作 A","动作 B","差异 A 减 B"])
    ax.set_ylim(-.47,2.56)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=GRID,lw=.7)
    ax.axvline(0,color=SLATE,lw=.9)
    for j,k in enumerate(("A_motion","B_motion","interaction")):
        row=contrast.loc["macro_f1",k]
        x=row.estimate
        ax.errorbar(x,2-j,xerr=[[x-row.simultaneous_low],[row.simultaneous_high-x]],
                    color=INK,marker="o",ms=7,lw=2,capsize=4)
        ax.text(row.simultaneous_high+.32,2-j,signed(x),ha="left",va="center",color=INK,fontweight="bold")
    note(fig,.046,.054,"C 取 83 帧减 0 帧的宏 F1 分差变化，再用训练录制的声音减去另一录制的声音。横线为三项 95% 同时范围，按人重抽 2,000 次。")
    emit(fig,"crossed")


def extrema():
    fig=canvas("从音频极值找回共同帧，重合量和存储精度都重要",
               "13 个 MFCC 系数  /  每块 84 帧  /  同一训练行至少两个系数出现相同的最小值或最大值",
               size=(14,7.5))
    curve=pd.read_csv(D/"extrema_curve.csv").query("adjacent==0")
    assert len(curve)==85
    panel=pd.read_csv(HERE/"prospective"/"summary.csv")
    panel=panel.query("cohort=='all' and side=='A' and rule=='unique' and h>0").sort_values("h")
    ax=axes(fig,[.084,.342,.39,.438],"A    只共用少数帧时，容易漏检")
    ax.set(xlim=(-1,86),ylim=(-4,108))
    ax.set_xticks([0,12,20,36,52,68,84])
    ax.set_yticks(np.arange(0,101,20))
    ax.set_ylabel("比例（%）",color=SLATE)
    ax.set_xlabel("两块声音共用的发布帧数",color=SLATE,labelpad=7)
    ax.grid(axis="y",color=GRID,lw=.8)
    ax.plot(curve.h,100*curve.min_or_max_p_empirical,color=SLATE,ls="--",lw=1.6,label="开发集 · 单系数命中")
    ax.plot(curve.h,curve.physical_rate,color=SEA,lw=2.4,label="开发集 · 真实来源得两票以上")
    ax.errorbar(panel.h,panel.locate_pct,yerr=np.maximum(0,np.stack([panel.locate_pct-panel.locate_low,
                  panel.locate_high-panel.locate_pct])),fmt="o",ms=6,capsize=2,color=COPPER,
                  label="另抽录制 · 唯一定位正确")
    for h,dy in ((1,0),(20,-10),(52,-10)):
        x=panel.loc[panel.h==h,"locate_pct"].iloc[0]
        if h==1:
            ax.annotate(f"{x:.1f}%",(h,x),xytext=(9,2),textcoords="data",color=COPPER,
                        fontsize=10,fontweight="bold",arrowprops=dict(arrowstyle="-",color=COPPER))
        else:
            ax.text(h+2.0,x+dy,f"{x:.1f}%",color=COPPER,fontsize=10,fontweight="bold")
    ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(-.05,-.245),fontsize=10,ncol=1,
              borderaxespad=0,labelcolor=INK)
    rates=pd.read_csv(D/"extrema_unique_summary.csv").query("scope=='all' and threshold==2 and side=='A'")
    ax=axes(fig,[.574,.342,.37,.438],"B    只保留两位小数，定位能力下降")
    ax.set_xlim(-.55,4.55)
    ax.set_ylim(-4,108)
    ax.set_xticks(range(5),["原精度","4 位","3 位","2 位","1 位"])
    ax.set_yticks(np.arange(0,101,20))
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=GRID,lw=.8)
    ax.set_ylabel("真实训练窗唯一定位率（%）",color=SLATE)
    ax.set_xlabel("极值保留的小数位数",color=SLATE,labelpad=7)
    for j,(h,c) in enumerate([(36,SEA),(52,VIOLET),(83,INK)]):
        t=rates[rates.h==h].set_index("precision").loc[["float32","dp4","dp3","dp2","dp1"]]
        z=100*t.unique_correct/t.queries
        ax.bar(np.arange(5)+.25*(j-1),z,width=.21,label=f"共用 {h} 帧",color=c)
        ax.text(3+.25*(j-1),z.iloc[3]+3,f"{z.iloc[3]:.1f}",va="bottom",ha="center",color=c,fontsize=9)
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.245),ncol=3,columnspacing=1,
              fontsize=10,handlelength=1.2,borderaxespad=0,labelcolor=INK)
    note(fig,.046,.077,"A 的开发集曲线用 1,164 个已知来源的目标核对真实帧位置。橙点在另外 1,332 个固定查询上检索 888 个训练窗，误差线按人重抽。")
    note(fig,.046,.032,"B 的每一档有 2,328 次查询，每次检索 776 个训练窗。两项定位实验都禁用在训练同列反复出现的值。未检出不能作为录制独立的证明。")
    emit(fig,"extrema")


if __name__=="__main__":
    crossed()
    extrema()
    _config.cleanup()
