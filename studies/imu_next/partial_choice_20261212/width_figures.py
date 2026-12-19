"""Context layout and paired selection diagnostics from the stored development tables."""
from figures import (HERE, np, pd, axes, canvas, note, emit, signed, _config, INK, SLATE,
                     GRAY, GRID, SEA, COPPER, VIOLET)
from matplotlib.lines import Line2D

BASE=HERE/"width"
LENGTHS=(84,168,257)
LAYOUT=((0,87,173),(0,45,89),(0,0,0))
HEADINGS=("84 帧    各窗分开","168 帧    各窗向外扩","257 帧    共用一份摘要")


def draw_input(fig):
    for i,(w,pos,title) in enumerate(zip(LENGTHS,LAYOUT,HEADINGS)):
        x=.079+i*.315
        ax=axes(fig,[x,.668,.234,.13],title)
        for j,left in enumerate(pos):
            color=COPPER if j==1 else SEA
            ax.barh(2-j,w,left=left,height=.54,color=color,alpha=.36)
            ax.barh(2-j,84,left=LAYOUT[0][j],height=.54,color=color)
        ax.set_xlim(-2,259)
        ax.set_ylim(-.56,2.56)
        ax.set_axisbelow(True)
        ax.set_yticks([2,1,0],["首窗","中窗","尾窗"])
        ax.set_xticks([0,87,173,257])
        ax.grid(axis="x",color=GRID,lw=.7)
        overlap=[min(pos[k]+w,pos[1]+w)-max(pos[k],pos[1]) for k in [0,2]]
        overlap=np.maximum(overlap,0)
        ax.set_xlabel(f"与中窗共用 {overlap[0]} / {overlap[1]} 帧",labelpad=6,color=SLATE)
    note(fig,.046,.548,"横轴是发布的 MFCC 帧边界。深色为原本对应的 84 帧，浅色为扩展部分。首尾动作从不重叠。")


def gaps(fig):
    scores=pd.read_csv(BASE/"choices.csv").query("panel==-1").set_index(["rule","width"])
    ax=axes(fig,[.109,.202,.346,.24],"A    同段验证把两法分差拉得更大")
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=GRID,lw=.7)
    ax.axvline(0,color=SLATE,lw=.9)
    ax.set_xlim(-2.75,3.35)
    ax.set_ylim(-.68,2.68)
    ax.set_yticks([2,1,0],[f"{w} 帧" for w in LENGTHS])
    ax.set_xticks([-2,-1,0,1,2,3])
    for i,w in enumerate(LENGTHS):
        y=2-i
        a=scores.loc[("all_A",w),"gap"]
        b=scores.loc[("all_B",w),"gap"]
        ax.plot([a,b],[y,y],color=GRAY,lw=1.4)
        for v,marker,color in ((a,"o",COPPER),(b,"s",SEA)):
            right=v==max(a,b)
            ax.scatter(v,y,marker=marker,color=color,s=75,zorder=4)
            ax.annotate(signed(v),(v,y),xytext=(10 if right else -10,0),textcoords="offset points",
                        va="center",ha="left" if right else "right",color=INK,fontweight="bold",fontsize=10)
    ax.set_xlabel("原尺度减统一 g 的宏 F1 分差，百分点",color=SLATE,labelpad=7)
    labels=[Line2D([],[],marker=m,color=c,ls="none",ms=7,label=l) for m,c,l in
            [("o",COPPER,"同录制 A"),("s",SEA,"另段 B")]]
    ax.legend(handles=labels,loc="upper center",bbox_to_anchor=(.5,-.30),frameon=False,ncol=2,fontsize=10)


def screening(fig):
    t=pd.read_csv(BASE/"screen.csv").query("panel==-1").set_index(["screen","width"])
    ax=axes(fig,[.592,.202,.345,.24],"B    混合两种验证窗后，筛查能纠正多少？")
    ax.set_xlim(24,84)
    ax.set_ylim(-.68,2.68)
    ax.set_yticks([2,1,0],[f"{w} 帧" for w in LENGTHS])
    ax.set_xticks([30,40,50,60,70,80])
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=GRID,lw=.7)
    for i,w in enumerate(LENGTHS):
        y=2-i
        values=[t.loc[(key,w),"native"] for key in ("all","extrema","other_record")]
        ax.plot([min(values),max(values)],[y,y],color=GRID,lw=1.4)
        for j,(val,marker,color) in enumerate(zip(values,("o","D","s"),(COPPER,VIOLET,SEA))):
            height=y+.25-.25*j
            ax.scatter(val,height,s=47,marker=marker,color=color,zorder=4)
            right=j!=2
            ax.annotate(f"{val:.2f}",(val,height),xytext=(8 if right else -8,0),
                        textcoords="offset points",ha="left" if right else "right",va="center",color=INK,fontsize=10)
    ax.set_xlabel("原尺度方案的宏 F1，百分制",color=SLATE,labelpad=7)
    labels=[Line2D([],[],marker=m,color=c,ls="none",ms=6,label=l) for m,c,l in
            [("o",COPPER,"全部混合"),("D",VIOLET,"极值筛查后"),("s",SEA,"按来源只留 B")]]
    ax.legend(handles=labels,loc="upper center",bbox_to_anchor=(.5,-.30),frameon=False,ncol=3,fontsize=10)


def main():
    fig=canvas("音频统计的范围一变，加速度处理的比较也会变",
               "ExtraSensory  ·  50 人，582 段开发录制  /  训练与验证使用同一取窗规则  /  128 棵树，40 个配对种子",
               size=(15,9.8))
    draw_input(fig)
    gaps(fig)
    screening(fig)
    note(fig,.046,.048,"168 帧时，整行比较没有命中。极值法找到了 2,328 次同段重合，另误报 2 次。84 帧时同段仍有共同背景，查重无法保证录制隔离。")
    emit(fig,"width")


if __name__=="__main__":
    try:
        main()
    finally:
        _config.cleanup()
