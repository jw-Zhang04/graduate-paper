from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
p=Path(__file__).resolve().parent
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
navy,teal,red='#183048','#097C79','#C45728'
fig,ax=plt.subplots(1,2,figsize=(13,5.6),gridspec_kw={'width_ratios':[1.16,1]})
fig.subplots_adjust(left=.105,right=.96,top=.78,bottom=.25,wspace=.40)
def label(x,y,t,size,weight=font,color=navy):
    fig.text(x,y,t,fontproperties=weight,fontsize=size,color=color)
label(.035,.91,'训练接触同一录制后，加速度处理的相对得分如何变化？',18,bold)
label(.035,.825,'A    两种辅助传感器下，去均值与 RMS 的反应不同',12,bold)
label(.59,.825,'B    减少记忆未能稳定提高留人表现',12,bold)
for a in ax:
    a.spines[:].set_visible(False)
    a.tick_params(length=0,labelcolor=navy,pad=8)
    a.grid(axis='x',color='#e2e9ec',lw=.7)
    a.set_axisbelow(True)
a=ax[0]
tab=pd.read_csv(p/'paired.csv')
items=[('processing','g-center',1),('usc','raw-center',1),('processing','rms-g',-1),('usc','raw-rms',1)]
for j,(key,m,sgn) in enumerate(items):
    for i,(v,c) in enumerate(zip(['natural','wide','shift'],[navy,teal,red])):
        r=tab[(tab.family==key)&(tab.contrast==m+'_'+v)].iloc[0]
        a.errorbar(sgn*r.estimate,3-j+.23*(1-i),xerr=r.estimate-r.joint_lo,fmt='o',capsize=3,lw=1.7,c=c,
                   label=['原位','扩窗','高共享'][i] if not j else None)
a.axvline(0,c=navy,ls='--',lw=.8)
a.axhline(1.5,c='#c0ccd4',lw=.7)
a.set_yticks([3,2,1,0],['声音 · 去均值','陀螺仪 · 去均值','声音 · RMS','陀螺仪 · RMS'],fontproperties=font)
a.set(xlim=(-13,4),ylim=(-.56,3.56),xticks=[-12,-9,-6,-3,0,3])
a.set_xlabel('保留原信号减去对照处理的分差变化 H（点）',fontproperties=font,labelpad=8,color=navy)
a.legend(loc='upper left',bbox_to_anchor=(-.14,-.23),ncol=3,frameon=False,prop=font)
a=ax[1]
tab=pd.read_csv(p/'held.csv')
a.set(ylim=(-.6,4.6),xlim=(0,68))
a.set_yticks(np.arange(4,-1,-1),['叶 1','叶 5','叶 20','L2 逻辑回归','RBF SVC'],fontproperties=font)
for j,r in tab.iterrows():
    for k,c,dy in [('M',red,.18),('test_pooled',teal,-.18)]:
        value=r[k]
        a.barh(4-j+dy,value,height=.27,color=c,label=('伪标签分窗优势' if k=='M' else '留人宏 F1') if not j else None)
        a.text(value+1,4-j+dy,f'{value:.2f}',va='center',size=9,color=navy)
a.set_xlabel('手机统一 g，数值按百分制报告',fontproperties=font,labelpad=8,color=navy)
a.legend(loc='upper left',bbox_to_anchor=(-.15,-.23),ncol=2,frameon=False,prop=font)
label(.035,.025,'左图为每库六项同时范围，固定预测后按人重抽。手机先统一为 g。右图两项来自不同评估任务，各模型均使用相同的留人划分。',10)
fig.savefig(p/'results.png',dpi=150)
