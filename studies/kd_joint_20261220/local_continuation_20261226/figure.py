"""Make the paper-figure draft after the two analysis passes."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
HERE=Path(__file__).resolve().parent
O=HERE/'outputs'
def main():
    t=pd.read_csv(O/'matched_access_effects.csv');g=pd.read_csv(O/'geometry_summary.csv')
    fig,axes=plt.subplots(1,3,figsize=(13.4,4.25),gridspec_kw={'width_ratios':[1.0,1.0,1.0]})
    fig.subplots_adjust(left=.12,right=.98,top=.80,bottom=.14,wspace=.34)
    cols=['#596e89','#d99629','#187d70']
    names=['3-axis','3-axis + derivative','6-axis with gyro']
    for i,(title,xlabel) in enumerate([('A   Teacher swap','Macro-F1 change (points)'),
                                        ('B   Group-average response','Stable error reduction (%)'),
                                        ('C   Within-group response','Stable error reduction (%)')]):
        ax=axes[i];ax.grid(axis='x',color='#edf0f3');ax.axvline(0,color='#75818c',lw=.85)
        for d,ds in enumerate(['UCI','MOT']):
            for j,a in enumerate(['s3','sd','s6']):
                y=(1-d)*4+(2-j)
                if i==0:r=t.query("dataset==@ds and contrast==@c",local_dict={'c':'target_'+a,'ds':ds}).iloc[0];v,lo,hi=[r[k] for k in ['mean','lo','hi']]
                else:
                    component=['group','within'][i-1]
                    piece=g[(g.dataset==ds)&(g.pairing=='cross')&(g.weighting=='window')&(g.component==component)&(g.metric=='gain_'+a)].iloc[0]
                    v,lo,hi=[100*piece[k] for k in ['value','lo','hi']]
                ax.errorbar(v,y,xerr=np.array([[max(v-lo,0)],[max(hi-v,0)]]),fmt='o',ms=6,color=cols[j],capsize=2.8,lw=1.35)
        ax.axhline(3,color='#c5cbd1',lw=.7)
        ax.set_title(title,loc='left',fontsize=12,fontweight='bold',pad=9);ax.set_xlabel(xlabel,fontsize=10)
        ax.set_yticks([6,5,4,2,1,0],labels=(names+names) if i==0 else ['']*6)
        ax.tick_params(axis='y',length=0,labelsize=9);ax.tick_params(axis='x',labelsize=9)
        ax.set_ylim(-.5,6.5)
        for side in ['top','left','right']:ax.spines[side].set_visible(False)
        if i==0:ax.set_xlim(-2,9)
        else:ax.set_xlim(-12,107);ax.set_xticks([0,25,50,75,100])
    for yy,ds in [(5,'UCI'),(1,'MOT')]:axes[0].text(-.46,yy,ds,transform=axes[0].get_yaxis_transform(),ha='right',va='center',fontweight='bold',fontsize=10)
    fig.suptitle('What transfers when the teacher gains a gyroscope?',x=.12,ha='left',y=.97,fontsize=17,fontweight='bold')
    for ext in ('svg','png'):
        dest=O/('teacher_transfer.'+ext)
        if dest.exists():raise FileExistsError(dest)
        fig.savefig(dest,dpi=160,bbox_inches='tight',facecolor='white')
    im=np.array(Image.open(O/'teacher_transfer.png').convert('RGB'))
    assert im.shape[1]>1500 and im.shape[0]>500 and np.std(im)>10
    print(im.shape)
if __name__=='__main__':main()
