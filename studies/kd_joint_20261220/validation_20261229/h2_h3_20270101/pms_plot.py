"""The points are person means, not individual sensor samples."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

D=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'font.size':11,'text.color':'#153446','axes.labelcolor':'#385367',
                     'xtick.color':'#385367','ytick.color':'#385367'})
colors=['#CB5339','#116AA2','#008578']
labels=['下楼','上楼','平走']
sets=['AICOS','MOT']


def panel(title,desc):
    fig,axes=plt.subplots(1,2,figsize=(12,5.4))
    fig.subplots_adjust(left=.09,right=.97,bottom=.19,top=.72,wspace=.28)
    fig.text(.045,.89,title,weight='bold',size=18)
    fig.text(.045,.805,desc,color='#526770')
    for ax in axes:
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e2e9ed')
        ax.axhline(0,color='#547182',lw=1)
    return fig,axes


def physical():
    df=pd.read_csv(D.parent/'runs'/D.name/'impact'/'marker_windows.csv.gz')
    m=df.groupby(['ds','person','action']).value.mean().unstack()[['down','up','walk']]
    fig,axes=panel('方向变化前后 80 毫秒，加速度大小如何变化？',
        '每条细线连接同一个人的三个动作均值。负值表示方向变化之后的模长乘积较大。数字为受试者等权均值。')
    for ds,ax in zip(sets,axes):
        a=m.loc[ds].values
        ax.set_title(('AICOS' if ds=='AICOS' else 'MotionSense')+f'   /   {len(a)} 人',loc='left',weight='bold')
        ax.plot(np.arange(3),a.T,c='#bbcad2',lw=.8,alpha=.7)
        for j,c in enumerate(colors):
            ax.scatter([j]*len(a),a[:,j],c=c,s=17,alpha=.62,zorder=3)
            v=a[:,j].mean()
            ax.plot([j-.14,j+.14],[v,v],color=c,lw=4,zorder=4)
            ax.text(j+.16,v,f'{v:+.3f}',color=c,va='center',weight='bold')
        ax.set(xlim=(-.3,2.55),ylim=(min(-.32,m.min().min()-.015),max(.32,m.max().max()+.015)),xticks=range(3),xticklabels=labels)
    axes[0].set_ylabel('前后不对称量')
    fig.text(.045,.04,'按真实动作分组，2 秒窗。时滞来自探索，信号方向不代表大腿朝向或脚着地时刻。',color='#526770',size=10)
    fig.savefig(D/'marker_people.png',dpi=150)
    plt.close(fig)


def algorithm():
    df=pd.read_csv(D/'pms_results.csv')
    s=df.query('axis=="6" and metric=="third_net"')
    fig,axes=panel('逐窗平滑量与错类分配，分别怎样改变楼梯判决？',
        '六轴教师  /  1,200 步  /  六种子  /  纵轴为第三类净纠正（百分点）。短线为库内按人重抽的 95% 描述区间。')
    for ds,ax in zip(sets,axes):
        ax.set_title('AICOS' if ds=='AICOS' else 'MotionSense',loc='left',weight='bold')
        for w,col,dx,name in [(1,colors[1],-.09,'6.8K'),(2,colors[2],.09,'25K')]:
            g=s[(s.ds==ds)&(s.width==w)].set_index('step').loc[['MP','SM','SP']]
            y=g['mean'].values
            ax.errorbar(np.arange(3)+dx,y,yerr=[y-g.lo,g.hi-y],fmt='o',color=col,capsize=4,label=name)
        ax.set(xlim=(-.45,2.45),ylim=(min(-2.7,s.lo.min()-.1),max(1.3,s.hi.max()+.2)),xticks=range(3),xticklabels=['总量 M−P','分配 S−M','全程 S−P'])
    axes[0].legend(frameon=False,ncol=2,loc='lower left')
    fig.text(.045,.04,'净纠正为从第三类错误变正确，减去从正确变第三类错误。每组按两个端点计算，分步净纠正不可直接相加。',color='#526770',size=10)
    fig.savefig(D/'pms_stairs.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    physical()
    algorithm()
