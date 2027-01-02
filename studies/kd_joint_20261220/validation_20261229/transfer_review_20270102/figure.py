"""Small multiples with paired bootstrap intervals, using the saved aggregate tables."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
P = Path(__file__).resolve().parent
q = pd.read_csv(P/'quality.csv').query("metric=='within' and contrast=='Wave-Shift'")
d = pd.read_csv(P/'changes.csv').query("metric=='gait' and window=='all'")
panels = [("真实测量的识别收益","步态召回差 · 真实值减基线",d[d.contrast=='Real-Base'],'#09796b',(-10,10)),
          ("三轴预测的准确度变化","组内 Q² 差 · 同步减错位",q,'#265f9e',(-12,25)),
          ("换成三轴预测后的识别收益","步态召回差 · 预测值减基线",d[d.contrast=='Wave-Base'],'#bd522f',(-10,10))]
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'font.size':11,'text.color':'#183548','ytick.color':'#183548','xtick.color':'#577182'})
fig,axes=plt.subplots(1,3,figsize=(13.5,5.3))
fig.subplots_adjust(left=.145,right=.98,bottom=.21,top=.70,wspace=.15)
fig.text(.025,.90,'真实时序量有助于识别的地方，三轴波形也能学好吗？',size=18,weight='bold')
fig.text(.025,.825,'同一批留出人员  /  5 个时滞  /  三库等权汇总  /  KU-HAR 另列',color='#577182')
for i,(title,sub,tab,color,limits) in enumerate(panels):
    ax=axes[i]
    ax.set(xlim=limits,ylim=(-.52,4.6),yticks=[4,3,2,1,0])
    ax.set_yticklabels(['AICOS   16 人','MotionSense   18 人','WISDM   36 人','三库   70 人','KU-HAR   13 人'] if i==0 else [])
    ax.set_title(title,loc='left',weight='bold',pad=19,color=color)
    ax.text(0,1.012,sub,transform=ax.transAxes,fontsize=10,color='#577182')
    ax.axhspan(.55,1.45,color='#eff4f8')
    ax.axvline(0,color='#97aab4',lw=1,ls='--')
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#ebeff1')
    ax.tick_params(length=0,pad=8)
    ax.spines[:].set_visible(False)
    for y,r in zip([4,3,2,1,0],tab.set_index('ds').loc[['AICOS','MOT','WISDM','main3','KU']].itertuples()):
        ax.plot([r.lo,r.hi],[y-.11]*2,color=color,lw=2,solid_capstyle='round')
        ax.plot(r.mean,y-.11,'D' if y==1 else 'o',color=color,ms=6)
        ax.text(r.mean,y+.09,f'{r.mean:+.2f}',ha='center',color=color,weight='bold')
fig.text(.025,.038,'单位为百分点。横线为按人重抽的 95% 描述区间。中图衡量同人同动作内的预测改善，与两侧的分类指标不同。',fontsize=10,color='#577182')
fig.savefig(P/'transfer.png',dpi=150)
