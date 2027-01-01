"""Post-hoc location sensitivity. Keep original labels and all main estimates."""
from residual_model import ROOT,summarize
from thigh import load,G,OUT
from residual_probe import natural,desc,rms
from check import lin,weights
import pandas as pd
import numpy as np

def independent(t,x):
    # Plain 3-axis only, no trial-1 recordings in training. Never use position to classify.
    z=x-x.mean(1,keepdims=True)
    e=np.linalg.norm(z,axis=2)
    power=(abs(np.fft.rfft(z*np.hanning(100)[None,:,None],axis=1))**2).sum(2)[:,1:]
    power/=power.sum(1,keepdims=True)
    speed=rms(np.diff(z,axis=1))/rms(z)
    features=np.c_[np.log(rms(z)),speed,e.max(1)/rms(z),power[:,:3].sum(1),power[:,3:6].sum(1),
                        power[:,6:12].sum(1),power[:,12:].sum(1)]
    pred=np.empty(len(t))
    for h in range(4):
        train=t.fold.ne(h)&t.trial.isin([2,7,8])
        test=t.fold.eq(h)
        assert not set(t.person[train])&set(t.person[test])
        w=weights(t.person.values[train],t.y.values[train])
        mu,beta=lin(features[train],w,np.where(t.y[train]==2,1.,-1.))
        pred[test]=(features[test]-mu)@beta
    return 100*(pred>0)

def main():
    t,g,w,a=load()
    d=natural(t)
    d['walk_probe']=independent(t,g-a/G)
    d['person']=t.person; d['trial']=t.trial;d['start']=t.start
    print('Walk probe: proportion called walk by trial',d.groupby('trial').walk_probe.mean())
    d.groupby(['person','trial']).walk_probe.mean().unstack().to_csv(ROOT/'walk_check.csv')
    seg=d.groupby(['person','trial'])
    d['end']=seg.cumcount(ascending=False)
    d['begin']=seg.cumcount()
    down=d[t.y==0].copy()
    for split in ('later','earlier'):
        with np.load(ROOT/(split+'.npz')) as f:
            mask=t.y.values[f['ids']]==0
            ids=f['ids'][mask];y=f['target'][mask];rot=f['rigid'][mask];slide=f['slide4'][mask]
        down.loc[ids,'fit']=100*(1-(rms(y-rot)/rms(y))**2)
        down.loc[ids,'newfit']=100*(1-(rms(y-slide)/rms(y))**2)
        down.loc[ids,'vfrac']=100*desc(y-rot,g[ids,10:-10])['vertical_frac']
        down.loc[ids,'split']=split
    assert len(down)==1071 and not down.isna().any().any()
    old=pd.read_csv(OUT/'thigh_windows.csv.gz').query("y==0 and model=='vector' and hz==6")
    keys=['person','trial','start']
    down=down.merge(old[keys].assign(heldfit=100*(1-old.error/old.reference)),on=keys,validate='1:1')
    assert len(down)==1071
    down.to_csv(ROOT/'position_windows.csv',index=False)
    metrics=['CE','to_walk','to_up','margin','Prior3','Prior6','SFixed6','walk_probe','fit','newfit','vfrac']
    bands=[]
    for key,s in down.groupby(['person','trial']):
        k=dict(person=key[0],trial=key[1])
        for i in range(6):bands.append(k|dict(section='end_'+str(i),**s[s.end==i][metrics].mean()))
        tail=s[s.end<3][metrics].mean()
        rest=s[s.end>=3][metrics].mean()
        bands.append(k|dict(section='last_three',**tail))
        bands.append(k|dict(section='rest',**rest))
        bands.append(k|dict(section='tail_minus_rest',**(tail-rest)))
    tab=pd.DataFrame(bands)
    a1=tab.query("trial==1").set_index(['person','section'])[metrics]
    a2=tab.query("trial==2").set_index(['person','section'])[metrics]
    tab=pd.concat([tab,(a1-a2).reset_index().assign(trial='one_minus_two')],ignore_index=True)
    r=summarize(tab,['trial','section'],'residual_position')
    print(r.query("section in ('last_three','rest','tail_minus_rest') and field in ('CE','to_walk','walk_probe')").round(2).to_string(index=False))
    # Re-rank the same physical scores on the remaining support, no refit.
    rows=[]
    for (split,p,trial),s in down.groupby(['split','person','trial']):
        for skip in [0,1,2,3,4]:
            sub=s[(s.end>=skip)&(s.begin>=skip)]
            for feature in ['fit','newfit','vfrac','heldfit']:
                order=sub.sort_values(feature)
                n=len(order)//2
                assert n>0
                diff=order.tail(n)[metrics].mean()-order.head(n)[metrics].mean()
                rows.append(dict(person=p,split=split,trial=trial,trim=skip,feature=feature,**diff))
    z=pd.DataFrame(rows)
    pooled=z.groupby(['person','split','trim','feature'])[metrics].mean().reset_index().assign(trial='both')
    z=pd.concat([z,pooled],ignore_index=True)
    r=summarize(z,['split','trial','trim','feature'],'residual_trim')
    print(r.query("split=='later' and trial=='both' and field=='CE' and feature=='fit'").round(3).to_string(index=False))
    assert abs(r.query("split=='later' and trial=='both' and trim==0 and feature=='fit' and field=='CE'")['mean'].item()+8.256)<.002
if __name__=='__main__':main()
