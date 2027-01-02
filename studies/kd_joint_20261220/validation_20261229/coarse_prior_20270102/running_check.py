"""Post-hoc. Is the running advantage driven by fewer false alarms or by ranking?"""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import rankdata
D=Path(__file__).resolve().parent
V=D.parent
rows=[]
for lib,lab in [('MOT','down up walk run stand sit'),('WISDM','walk run stairs sit stand'),('AICOS','walk run up down sit stand')]:
    names=lab.split()
    run=names.index('run')
    walk=[names.index(c) for c in ('walk','up','down','stairs') if c in names]
    for f in sorted((V/'runs'/D.name).glob(lib+'_*.npz')):
        _,h,s=f.stem.split('_')
        with np.load(f) as z,np.load(V/'runs/fixed'/(f.stem+'_1200_w1.npz')) as old:
            y=z['y']
            np.testing.assert_array_equal(y,old['y'])
            np.testing.assert_array_equal(z['person'],old['person'])
            for model in ('P6','Reverse','LS10','Coarse','Group'):
                scores=(old if model=='LS10' else z)[model].astype(float)
                pred=scores.argmax(1)
                for person in np.unique(z['person']):
                    take=z['person']==person
                    pos=(y==run)&take
                    n=int(pos.sum())
                    vals=[]
                    for rival in walk:
                        neg=take&(y==rival)
                        keep=neg|pos
                        m=scores[keep,run]-scores[keep,rival]
                        ranks=rankdata(m)
                        auc=(ranks[pos[keep]].sum()-n*(n+1)/2)/(n*neg.sum())
                        vals.append([100*(pred[neg]==run).mean(),100*auc,100*m[pos[keep]].mean(),100*m[neg[keep]].mean()])
                    fp,auc,u,v=np.mean(vals,axis=0)
                    rows.append([lib,h,s,person,model,fp,100*(pred[pos]==run).mean(),auc,u/100,v/100])
cols=['gait_to_run','run_recall','pair_auc','run_margin','other_margin']
x=pd.DataFrame(rows,columns=['ds','fold','seed','person','model',*cols])
assert len(x)==(72*6+22*2)*5 and x.pair_auc.between(0,100).all()
m=x.groupby(['ds','model'])[cols].mean()
m.to_csv(D/'running.csv',float_format='%.7f')
print(m.round(4).to_string())
a=pd.read_csv(D/'actions.csv')
g=a[a.truth.isin(['walk','stairs','down','up'])].groupby(['ds','model']).run.mean()
np.testing.assert_allclose(m.gait_to_run,g,atol=1e-6)
rng=np.random.default_rng(49)
out=[]
for ds,sub in x.groupby('ds'):
    def per(c):
        return sub[sub.model==c].groupby('person')[cols].mean()
    p=per('P6')
    b=rng.integers(len(p),size=(10000,len(p)))
    for model in ['Reverse','LS10','Coarse','Group']:
        d=p-per(model)
        limits=np.quantile(d.values[b].mean(1),[.025,.975],axis=0)
        for key,center,(lo,hi) in zip(cols,d.mean(),limits.T):
            out.append([ds,model,key,center,lo,hi])
t=pd.DataFrame(out,columns=['ds','reference','metric','P6_minus_ref','lo','hi'])
t.to_csv(D/'running_deltas.csv',index=False,float_format='%.7f')
print(t[t.reference.isin(['Reverse','LS10'])].round(3).to_string(index=False))
