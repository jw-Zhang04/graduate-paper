"""Post-hoc counterfactual only. Match P6 running counts within each evaluation fold without true labels."""
from pathlib import Path
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
V=D.parent
rows=[]
for f in sorted((V/'runs'/D.name).glob('*.npz')):
    lib,h,s=f.stem.split('_')
    run,walk,stairs={'MOT':(3,2,[0,1]),'WISDM':(1,0,[2]),'AICOS':(1,0,[2,3])}[lib]
    with np.load(V/'runs/fixed'/(f.stem+'_1200_w1.npz')) as o:
        a=o['LS10'].astype(float)
        b=o['Prior6'].argmax(1)
        base=a.argmax(1)
        dif=a[:,run]-np.delete(a,run,axis=1).max(1)
        n=int((b==run).sum())
        assert 0<n<len(a)
        hi,lo=np.sort(dif)[::-1][n-1:n+1]
        assert hi>lo
        cut=np.clip(0,lo,hi) if np.sum(base==run)==n else (hi+lo)/2
        a[:,run]-=cut
        pred=a.argmax(1)
        assert np.sum(pred==run)==n
        y=o['y']
        k=a.shape[1]
        for p in np.unique(o['person']):
            i=o['person']==p
            def metrics(c):
                cm=np.bincount(k*y[i]+c[i],minlength=k*k).reshape(k,k)
                r=100*cm/cm.sum(1,keepdims=True)
                return np.array([(200*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean(),
                                 r[[walk,*stairs],run].mean(),r[run,run],r[walk,stairs].sum(),r[stairs,walk].mean()])
            for mode,z in [('shift',pred),('P6',b)]:
                rows.append([lib,h,s,p,mode,(-cut if mode=='shift' else 0.),*list(metrics(z)-metrics(base)),
                             (z[i]!=b[i]).mean()*100,((z[i]==run)!=(b[i]==run)).mean()*100])
metrics=['F1','gait_to_run','run_recall','walk_to_stairs','stairs_to_walk']
data=pd.DataFrame(rows,columns=['ds','fold','seed','person','mode','offset',*metrics,'disagree','run_disagree'])
assert len(data)==2*(72*6+22*2)
print(data.groupby(['ds','mode'])[['offset',*metrics,'disagree','run_disagree']].mean().round(4).to_string())
print(data[data['mode']=='shift'].groupby(['ds','seed','fold']).offset.first().groupby(level=0).agg(['min','max',lambda x:(x<0).sum()]))
data.groupby(['ds','seed','fold','mode'])[['offset',*metrics,'disagree','run_disagree']].mean().to_csv(D/'offset_folds.csv',float_format='%.7f')
data.groupby(['ds','mode'])[['offset',*metrics,'disagree','run_disagree']].mean().to_csv(D/'offset.csv',float_format='%.7f')
diff=data.set_index(['ds','person','seed','mode'])[metrics].unstack('mode')
d=diff.xs('P6',axis=1,level=1)-diff.xs('shift',axis=1,level=1)
rng=np.random.default_rng(20270103)
out=[]
for key,g in d.groupby(level='ds'):
    x=g.groupby(level='person').mean().values
    sim=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
    out.append((key,sim))
    print(key,x.mean(0).round(3),np.percentile(sim[:,0],[2.5,97.5]).round(3))
print('MW',np.percentile(np.mean([s[:,0] for lib,s in out if lib!='AICOS'],0),[2.5,97.5]))
