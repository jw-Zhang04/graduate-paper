"""Scores, dispersion and coverage of window screening versus grouped cross-validation."""
from figures import HERE, np, pd, axes, canvas, note, emit, _config, INK, SLATE, GRAY, GRID, SEA, COPPER, VIOLET

VIEWS=("row_all","row_auto","row_clean","record_all")
LABELS=("按窗随机划分","筛掉可疑窗","按来源只留未见段","按段分组重训")
COLORS=(COPPER,VIOLET,SLATE,SEA)
WIDTHS=(84,168,257)


def plot():
    data=pd.read_csv(HERE/"width"/"random_by_split.csv")
    table=pd.read_csv(HERE/"width"/"random_summary.csv").set_index(["width","view"])
    assert len(data)==720 and (table.replicates==40).all()
    fig=canvas("筛掉可疑验证窗后，分数和处理选择能恢复多少？",
               "ExtraSensory  ·  582 段录制，1,746 窗  /  40 次三折划分，每次两套配对森林  /  每折均用 1,164 窗训练",
               size=(15.3,9.4))
    x0=axes(fig,[.209,.186,.291,.585],"A    原尺度宏 F1")
    x1=axes(fig,[.554,.186,.215,.585],"B    原尺度减统一 g")
    x2=axes(fig,[.802,.186,.17,.585],"")
    for ax in [x0,x1,x2]:
        ax.set_ylim(-.6,13.6)
        ax.set_yticks([])
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=GRID,lw=.7)
        for y in (4,9):
            ax.axhline(y,color=GRID,lw=.85)
    x0.set(xlim=(8,101),xticks=[10,25,40,55,70,85,100])
    x0.set_xlabel("宏 F1（百分制）",labelpad=9,color=SLATE)
    lim=max(6,int(np.ceil(data.gap.abs().max())))
    x1.set(xlim=(-lim-.3,lim+.3),xticks=[-6,-3,0,3,6])
    x1.axvline(0,color=SLATE,lw=.85)
    x1.set_xlabel("分差（百分点）",labelpad=9,color=SLATE)
    x2.set(xlim=(0,1),xticks=[])
    for xx,title in zip((.20,.75),("保留窗数","同选次数")):
        x2.text(xx,1.046,title,ha="center",va="bottom",transform=x2.transAxes,color=INK,
                fontsize=12,fontweight="bold")
    pos=[]
    for i,width in enumerate(WIDTHS):
        high=13-i*5
        x0.text(-.49,high-1.5,f"{width} 帧",ha="center",va="center",
                transform=x0.get_yaxis_transform(),color=INK,fontweight="bold",fontsize=12)
        for j,(view,col) in enumerate(zip(VIEWS,COLORS)):
            y=high-j
            pos.append(y)
            row=table.loc[(width,view)]
            block=data[(data.width==width)&(data["view"]==view)].sort_values("split")
            assert len(block)==40
            for ax,key in ((x0,"native"),(x1,"gap")):
                values=block[key].to_numpy()
                np.testing.assert_allclose(values.mean(),row[key],atol=1e-8)
                jitter=((np.arange(len(values))*13)%40-19.5)/95
                ax.scatter(values,y+jitter,c=col,s=12,edgecolors="none",alpha=.46)
                ax.plot(values.mean(),y,marker="D",markersize=6,mec="white",mew=.65,color=col)
            x2.text(.20,y,f"{row.kept:,.0f}",color=INK,ha="center",va="center",fontsize=11)
            label="参照" if view=="record_all" else f"{row.same_group:.0f} / 40"
            x2.text(.75,y,label,color=SLATE if view=="record_all" else INK,ha="center",va="center",fontsize=11)
    x0.set_yticks(pos,list(LABELS)*3,fontsize=10.5)
    note(fig,.046,.079,"小点是每次划分的两套森林均分，菱形为 40 次均值。保留窗数取平均后四舍五入。同选指三候选中选中的处理与当次按段重训相同。")
    note(fig,.046,.042,"前 3 行做法均使用按窗划分的模型，只改变验证清单。按段重训时每窗都在整段未进入训练的条件下评分。不同划分反复使用同一批人。")
    emit(fig,"random")


if __name__=="__main__":
    plot()
    _config.cleanup()
