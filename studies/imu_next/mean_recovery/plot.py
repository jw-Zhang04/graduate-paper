"""Read only published contrasts, including the simultaneous ranges."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
P=Path(__file__).resolve().parent
reg=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
ink='#16324A'
fig=plt.figure(figsize=(11.5,7.2),facecolor='white')
def txt(x,y,s,size=11,c=ink,weight=False):
    fig.text(x,y,s,fontsize=size,color=c,fontproperties=bold if weight else reg,va='center')
txt(.043,.944,'补回均值方向后，动作识别和同源增益怎样变化？',19,weight=True)
txt(.043,.89,'相对逐轴去均值的宏 F1 变化（点）    ·    圆点为估计值，横线为组内 95% 同时范围',11,'#516679')
for j,(ds,lab,color) in enumerate([('phone','手机  /  ExtraSensory','#007A77'),('usc','USC-HAD','#4259A0')]):
    left=.238+.38*j
    txt(left+.064,.816,lab,13,color,True)
    ax=fig.add_axes([left,.185,.32,.58])
    ax.set(xlim=(-16,16),ylim=(-.5,4.5),xticks=[-15,-10,-5,0,5,10,15],yticks=[])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors='#546879',labelsize=10,pad=7)
    ax.grid(axis='x',color='#e6ecf1')
    ax.axvline(0,c=ink,lw=1)
    ax.axhline(2.5,c='#b7c7d4',ls='--',lw=1)
    for i,(key,label) in enumerate([('minus_center_motion','仅加速度识别'),('minus_center_D_shift','高共享下同源增益 D'),
                  ('seen','已见用户'),('unseen','未见用户'),('change','未见减已见')]):
        path='mechanism' if i<2 else 'rotation'
        d=pd.read_csv(P/f'{path}_tests.csv').set_index(['group','contrast'])
        r=d.loc[(ds,'direction_'+key)]
        y=4-i
        if not j:txt(.044,.185+.58*(y+.5)/5,label)
        ax.plot([r.joint_lo,r.joint_hi],[y,y],lw=3,c=color,solid_capstyle='round')
        ax.scatter([r.estimate],[y],s=70,color=color,edgecolor='white',zorder=5)
        ax.text(r.estimate,y+.21,f'{r.estimate:+.2f}',color=color,ha='center',fontsize=11,weight='bold')
txt(.043,.093,'上两行固定验证输入，只改变训练中辅助信号的来源来计算 D。下三行仅用加速度，轮换留人折，复用同一组模型。',10)
txt(.043,.05,'两项实验的训练量不同。留人轮换为追加分析。区间按人配对重抽，未包括重新采集和重新训练的不确定性。',10,'#516679')
fig.savefig(P/'results.png',dpi=145)
