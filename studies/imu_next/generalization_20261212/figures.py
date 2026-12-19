"""Regenerate the static, manuscript-ready figures directly from the reported CSV data."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator

HERE=Path(__file__).resolve().parent
OUT=HERE/'figures'
FONT='Microsoft YaHei'
mpl.rcParams.update({'font.family':FONT,'font.size':12,'axes.unicode_minus':False,
                      'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                      'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
TEXT='#192e40';SUB='#486173';BLUE='#19688f'; GREEN='#007d68';RUST='#af4e31'; GRID='#d5dfe4'


def load(name):
    return pd.read_csv(HERE/(name+'.csv'))


def page(title,sub,h=7.0):
    fig=plt.figure(figsize=(13.4,h),facecolor='white')
    fig.text(.036,.945,title,fontsize=21,color=TEXT,va='top',weight='bold')
    fig.text(.037,.863,sub,fontsize=12.5,color=SUB,va='top')
    return fig


def output(fig,stem):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/(stem+'.png'),dpi=145,facecolor='white')
    plt.close(fig)


def effects():
    settings=[('unseen','capacity','按内层宏 F1 选模型'),('unseen','diversity','三窗分取三段'),
              ('unseen','more_data','增加训练来源'),('usc/main_unseen','capacity','按内层宏 F1 选模型'),
              ('usc/main_unseen','diversity','三窗分取三段')]
    fig=page('评价新用户时，哪种训练调整更有用？','点为 30 个配对种子的平均差，横线为各库内按人重抽的 95% 同时范围。正值表示调整后提高。')
    y=[4.55,3.70,2.85,1.30,.45]
    for yp,(_,_,label) in zip(y,settings):
        fig.text(.036,.205+.555*(yp+.1)/5.1,label,va='center',fontsize=12,color=TEXT)
    for yp,txt in [(5.31,'ExtraSensory    49 人 · 500 段'),(2.06,'USC-HAD    14 人 · 330 试次')]:
        fig.text(.036,.205+.555*(yp+.1)/5.1,txt,color=SUB,fontsize=12,va='center',weight='bold')
    for i,(metric,title) in enumerate([('macro_f1','宏 F1 变化（百分点）'),('accuracy','准确率变化（百分点）')]):
        ax=fig.add_axes([.275+i*.373,.205,.306,.555])
        ax.set_xlim(-10,7.25)
        ax.set_ylim(-.1,5)
        ax.set_xticks([-9,-6,-3,0,3,6])
        ax.set_yticks([])
        ax.set_title(title,fontsize=14,loc='left',pad=12,color=TEXT)
        ax.tick_params(axis='x',colors=SUB,pad=7)
        ax.grid(axis='x',color=GRID,linewidth=.8)
        ax.axvline(0,color=SUB,linewidth=1.2)
        for yp,(src,case,_) in zip(y,settings):
            d=load(src+'_effects')
            row=d[(d.comparison==case)&(d.metric==metric)].iloc[0]
            x=row.change
            hue=BLUE if src=='unseen' else GREEN
            ax.plot([row.family_lo,row.family_hi],[yp,yp],lw=2.4,color=hue,solid_capstyle='round')
            ax.plot(x,yp,'o' if src=='unseen' else 'D',ms=8,mec='white',mew=1.2,color=hue)
            ax.text(7.7,yp,f'{x:+.2f}',color=TEXT,va='center',fontsize=12)
    fig.text(.037,.094,'选型、扩充训练分别与原 128 棵树比较。分散取窗与同一段取三窗比较，每组训练窗数相同。',color=SUB,fontsize=11.5)
    fig.text(.037,.041,'ExtraSensory 仍按固定 15 类计分，实际覆盖 14 类。两库各自训练，伴随信号分别为声音和陀螺仪。',color=SUB,fontsize=11.5)
    output(fig,'interventions')


def selection():
    d=load('inner_margin').query("source=='dev'").sort_values('outer')
    q=load('capacity_folds').sort_values('outer')
    fig=page('内层只领先 0.035 点的一折，贡献了 78% 的准确率损失',
             'ExtraSensory · 原 582 段开发数据，按外层留人折分别选择。折号沿用公开划分，从 0 开始。')
    i=np.arange(5)
    for k,(x,title,lo,hi,ticks) in enumerate([
            (d.f1_margin,'内层第一名领先第二名的宏 F1',-.03,1.13,[0,.25,.5,.75,1]),
            (q.delta,'新录制上相对原模型的准确率变化',-17,2.6,[-15,-10,-5,0])]):
        ax=fig.add_axes([.205+k*.407,.213,.329,.52])
        ax.set_ylim(4.52,-.52)
        ax.set_xlim(lo,hi)
        ax.set_yticks(i)
        names=['折 '+str(j)+'    叶 '+str(l) for j,l in zip(i,[5,5,20,5,5])]
        ax.set_yticklabels(names if k==0 else ['']*5,color=TEXT)
        ax.tick_params(axis='y',pad=20)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.tick_params(axis='x',colors=SUB,pad=10)
        ax.grid(axis='x',color=GRID,lw=.8)
        ax.axvline(0,color=SUB,lw=1.2)
        ax.set_title(title,loc='left',fontsize=14,pad=15,color=TEXT)
        for j,val in enumerate(x):
            color=RUST if j==2 else BLUE
            ax.plot([0,val],[j,j],color=color,linewidth=3)
            ax.plot(val,j,'o',ms=8,mec='white',mew=1,color=color)
            label=f'{val:.3f}' if k==0 else f'{val:+.2f}'
            ax.text(val+(.043 if k==0 else .55),j,label,color=color,va='center',fontsize=12,
                    bbox={'facecolor':'white','edgecolor':'none','pad':.35})
    fig.text(.037,.093,'叶表示每个叶节点所需的最少样本数。折 2 的训练内层按人重抽 2,000 次，只有 48.8% 仍选择叶 20。',fontsize=11.5,color=SUB)
    fig.text(.037,.04,'右图按折给出百分点。折 2 有 143 / 500 段，对总体准确率变化贡献 −4.28 个百分点。',fontsize=11.5,color=SUB)
    output(fig,'selection')


def leakage():
    d=load('usc/split_scores').set_index('view').macro_f1
    groups=[('row','随机分窗'),('trial','按试次分组'),('person','按人分组')]
    fig=page('标签被打乱，随机分窗仍能得到 74.05 分','USC-HAD · 14 人、495 次开发试次。每段三个不重叠的加速度窗，改变配对陀螺仪所覆盖的时间范围。')
    for i,(signal,title) in enumerate([('raw','真实标签'),('perm','同一人内按试次打乱标签')]):
        ax=fig.add_axes([.141+.456*i,.238,.33,.458])
        ax.set_title(title,fontsize=14,loc='left',pad=16,color=TEXT)
        ax.set_xlim(0,108)
        ax.set_ylim(2.45,-.48)
        ax.set_yticks(np.arange(3),[g[1] for g in groups])
        ax.tick_params(axis='y',pad=11,colors=TEXT)
        ax.set_xticks([0,20,40,60,80,100])
        ax.tick_params(axis='x',pad=8,colors=SUB)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color=GRID,lw=.8)
        for j,(method,_) in enumerate(groups):
            for width,offset,color in [(200,-.16,BLUE),(400,.16,GREEN)]:
                val=d[method+'_'+signal+str(width)]
                ax.barh(j+offset,val,color=color,height=.255)
                ax.text(val+1.5,j+offset,f'{val:.2f}',va='center',fontsize=11.2,color=TEXT)
    for x,txt,hue in [(.14,'200 点，两个相邻窗不共用采样点',BLUE),(.59,'400 点，相邻窗共用 300 点',GREEN)]:
        fig.text(x,.786,'■',color=hue,fontsize=14,va='center')
        fig.text(x+.024,.786,txt,color=SUB,fontsize=12,va='center')
    fig.text(.037,.106,'分数为 12 类宏 F1（百分制）。右图同一试次内三个窗使用相同的打乱标签，训练和计分都用这套标签。',fontsize=11.5,color=SUB)
    fig.text(.037,.05,'随机分窗和按试次分组均为三折、每折训练 990 窗。按人分组为七折，评价的是新用户。',fontsize=11.5,color=SUB)
    output(fig,'permutations')


def breadth():
    panels=[('pool','手机训练池留人','56 人 / 1,514 段'),('first','手机首批','49 人 / 500 段'),
            ('second','手机次批','44 人 / 340 段'),('usc','USC-HAD','14 人 / 330 次'),
            ('utd','UTD-MHAD','8 人 / 213 次')]
    fig=page('同类训练预算固定为每组九窗，多覆盖人还是多覆盖录制？',
             '先把三次录制从一人分给三人，再让这三人各提供三次录制。两步都保留首、中、尾各三个窗。',8.35)
    for x,key,hue,title in [(.037,'●',BLUE,'增加人，三次录制从一人变为三人'),
                            (.54,'◆',GREEN,'增加录制，三人共三次变为共九次')]:
        fig.text(x,.786,key,va='center',color=hue,fontsize=16)
        fig.text(x+.025,.786,title,va='center',color=TEXT,fontsize=12.6)
    top,bot=.664,.178
    for i,(metric,heading) in enumerate([('macro_f1','宏 F1 变化（百分点）'),('accuracy','准确率变化（百分点）')]):
        ax=fig.add_axes([.215+.405*i,bot,.32,top-bot])
        ax.set(xlim=(-2,9),ylim=(4.50,-.50),yticks=[],xticks=[-2,0,2,4,6,8])
        ax.grid(axis='x',color=GRID,linewidth=.8)
        ax.axvline(0,color=SUB,linewidth=1.15)
        ax.tick_params(axis='x',pad=7,colors=SUB)
        ax.set_title(heading,loc='left',color=TEXT,pad=12,fontsize=14)
        for j,(name,label,n) in enumerate(panels):
            d=load('breadth/'+name+'_effects')
            if not i:
                y=top-(j+.5)*(top-bot)/5
                fig.text(.037,y+.014,label,fontsize=12.5,color=TEXT,va='center',weight='bold')
                fig.text(.037,y-.018,n,fontsize=11,color=SUB,va='center')
            if j: ax.axhline(j-.5,linewidth=.75,color=GRID,zorder=0)
            for case,offset,hue,mark in [('people',-.171,BLUE,'o'),('recordings',.171,GREEN,'D')]:
                z=d[(d.comparison==case)&(d.metric==metric)].iloc[0]
                assert -2<z.family_lo<z.change<z.family_hi<9
                yy=j+offset
                ax.plot([z.family_lo,z.family_hi],[yy,yy],lw=2.3,color=hue,solid_capstyle='round')
                ax.plot(z.change,yy,mark,ms=8,mec='white',mew=1,color=hue)
                ax.text(9.24,yy,f'{z.change:+.2f}',fontsize=11.2,va='center',color=TEXT)
    fig.text(.037,.088,'点为 30 个配对种子的平均变化。横线为按人重抽 2,000 次所得的 95% 同时范围，每批校正六项差值。',fontsize=11.3,color=SUB)
    fig.text(.037,.043,'三行手机数据分别计分，受测人有重合。各库单独训练并留人验证。本图为补充实验。',fontsize=11.3,color=SUB)
    output(fig,'breadth')


def history():
    d=load('history/effects').query("model=='leaf1'")
    ppl=load('history/people').query("model=='leaf1'")
    fig=page('同一个动作该让谁示范，取决于将来要识别谁的哪些动作',
             '每类六次录制，从两人各三次改为六人各一次。横轴是窗准确率的变化（百分点），正值表示六人覆盖更好。',7.9)
    top,base=.684,.219
    for j,(role,title,detail) in enumerate([('seen','本人示范过该动作','三次改为一次'),
                                             ('new','本人只示范过其他动作','零次改为一次'),
                                             ('unseen','本人完全留出','两种安排都没见过本人')]):
        y=top-(j+.5)*(top-base)/3
        fig.text(.037,y+.014,title,fontsize=12.8,color=TEXT,va='center',weight='bold')
        fig.text(.037,y-.023,detail,fontsize=11.1,color=SUB,va='center')
    for i,(key,label) in enumerate([('usc','USC-HAD    11 人，264 次试验'),
                                     ('utd','UTD-MHAD    8 人，213 次试验')]):
        ax=fig.add_axes([.258+.376*i,base,.329,top-base])
        ax.set(xlim=(-30,50),ylim=(2.5,-.5),yticks=[],xticks=[-20,0,20,40])
        ax.set_title(label,loc='left',color=TEXT,pad=15,fontsize=13.4)
        ax.grid(axis='x',lw=.75,color=GRID)
        ax.axvline(0,color=SUB,lw=1.2)
        ax.tick_params(axis='x',pad=7,colors=SUB)
        for j,role in enumerate(['seen','new','unseen']):
            row=d[(d.source==key)&(d.contrast==role)].iloc[0]
            values=ppl[(ppl.source==key)&(ppl.role==role)].sort_values('person').change.to_numpy()
            assert abs(row.change-values.mean())<1e-6 and np.all((-30<values)&(values<50))
            hue=RUST if row.change<0 else GREEN
            if j: ax.axhline(j-.5,lw=.8,color=GRID,zorder=0)
            levels=[]
            for n,x in enumerate(values):
                free=next(t for t in [0,1,-1,2,-2,3,-3,4,-4,5,-5]
                          if all(t!=z or abs(x-values[m])>1.26 for m,z in enumerate(levels)))
                levels.append(free)
            ax.scatter(values,j+.174+.058*np.array(levels),s=18,marker='o',
                       color=hue,alpha=.78,linewidths=0,zorder=3)
            ax.plot([row.simultaneous_lo,row.simultaneous_hi],[j-.18]*2,lw=2.7,color=hue,solid_capstyle='round')
            ax.plot(row.change,j-.18,'D',ms=8,mec='white',mew=1.2,color=hue)
            ax.text(row.simultaneous_hi+2.7,j-.18,f'{row.change:+.2f}',fontsize=12,color=TEXT,va='center',
                    bbox=dict(facecolor='white',edgecolor='none',pad=.65))
    fig.text(.037,.099,'菱形为逐人等权均值，横线为八项差值的 95% 同时范围，小点为每位受测者的平均变化。三行用同一批测试录制。',color=SUB,fontsize=11.3)
    fig.text(.037,.047,'前两行按原来的两人分配区分。改为六人覆盖后，第二行多了一次本人的目标动作示范。UTD-MHAD 只取中央 105 点。',color=SUB,fontsize=11.3)
    output(fig,'history')


if __name__=='__main__':
    effects()
    selection()
    leakage()
    breadth()
    history()
