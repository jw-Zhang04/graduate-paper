"""Paper figure: movement of the preprocessing gap at fixed, untrained motion."""
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

F = Path(__file__).resolve().parent
P = F.parents[1]/'partial_choice_20261212'/'diagnostics'
mpl.rcParams.update({'font.family':'Microsoft YaHei', 'font.size':12,
                     'axes.unicode_minus':False, 'pdf.fonttype':42})
INK, SUB, GRID = '#162e41', '#405a69', '#dbe4e9'
COLORS = ['#ab4528', '#006e77']


def values():
    phone = pd.read_csv(P/'crossed_cells.csv').query("mode=='trees128' and metric=='macro_f1'")
    fihi = pd.read_csv(F/'move_effects.csv').query("metric=='macro_f1'").set_index('contrast')
    ref = pd.read_csv(P/'crossed_contrasts.csv').query(
        "mode=='trees128' and metric=='macro_f1' and contrast=='B_motion'").iloc[0]
    first = phone.pivot(index='cell', columns='h', values='gap').loc[['BA','BB'],[0,83]].to_numpy()
    second = fihi.loc[['BA_0','BA_299','BB_0','BB_299'],'change'].to_numpy().reshape(2,2)
    for block, effect in [(first, (ref.estimate, ref.simultaneous_low, ref.simultaneous_high)),
                          (second, fihi.loc['fixed_B',['change','simultaneous_lo','simultaneous_hi']])]:
        estimate, lo, hi = effect
        assert abs(np.diff(block,axis=1).ravel() @ [1,-1] - estimate) < 1e-6
        yield block, (estimate,lo,hi)


def signed(x):
    return f'{x:+.2f}'.replace('-', '−')


def main():
    fig = plt.figure(figsize=(12.8,6.6), facecolor='white')
    fig.text(.045,.95,'固定未进训练的动作录制后，训练用过的声音仍能放大或缩小分差',
             va='top', color=INK, fontsize=19, weight='bold')
    fig.text(.045,.852,'纵轴为宏 F1 分差（百分点）', color=SUB)
    handles = [Line2D([],[], marker=marker, color=col, lw=2.3, ls=ls, markersize=7)
               for marker,col,ls in zip(['o','s'],COLORS,['-','--'])]
    fig.legend(handles,['配训练录制的声音','配动作自己的声音'],ncol=2,frameon=False,
               loc='center right',bbox_to_anchor=(.963,.861),labelcolor=INK)
    names=['ExtraSensory   ·   50 人','FiHi   ·   15 人']
    subs=['手机发布数值 减 统一到 g','加速度原值 减 逐轴去均值']
    labels=['移近中窗（83/84 帧）','移近中窗（299/300 行）']
    for i, (gaps, (est,lo,hi)) in enumerate(values()):
        left=.075+.478*i
        center=left+.194
        ax=fig.add_axes([left,.236,.388,.446])
        fig.text(center,.772,names[i],ha='center',color=INK,fontsize=15,weight='bold')
        fig.text(center,.719,subs[i],ha='center',color=SUB,fontsize=11)
        ax.set(xlim=(-.32,1.32),ylim=(-2.5,19.3))
        ax.set_xticks([0,1], ['原位置',labels[i]])
        ax.set_yticks([0,5,10,15])
        ax.tick_params(length=0,colors=SUB,labelsize=11,pad=6)
        ax.spines[:].set_visible(False)
        for y in (0,5,10,15):
            ax.axhline(y,color='#96aab4' if y==0 else GRID,lw=1,zorder=0)
        for r,row in enumerate(gaps):
            ax.plot([0,1],row,marker=['o','s'][r],ls=['-','--'][r],
                    markersize=10 if r==0 else 6.5,color=COLORS[r],mec='white',mew=.9,lw=2.6)
            for x,y in enumerate(row):
                # Separate nearby labels while keeping the true positions of all observations.
                close = abs(gaps[1-r,x]-y)<2.5
                dy = (9 if y>gaps[1-r,x] else -14) if close else 0
                ax.annotate(signed(y),(x,y),xytext=(-10 if x==0 else 10,dy),
                            textcoords='offset points',va='center',ha='right' if x==0 else 'left',
                            color=COLORS[r],weight='bold',fontsize=12,
                            bbox=dict(facecolor='white', edgecolor='none', pad=.5))
        fig.text(center,.113,f'净变化  {signed(est)}   [{signed(lo)}, {signed(hi)}]',
                 ha='center',color=INK,fontsize=13,weight='bold')
    fig.text(.5,.034,'净变化为实线的变化量减去虚线的变化量。方括号为各库内按人重抽的 95% 同时范围。虚线始终与训练共享零行。',
             color=SUB,ha='center',fontsize=10.3)
    fig.savefig(F/'paired_sources.png',dpi=150)
    fig.savefig(F/'paired_sources.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
