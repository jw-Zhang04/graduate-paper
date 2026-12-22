"""Previously identified MotionSense walk-to-downstairs error at longer budgets."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
d=pd.read_csv(HERE.parents[2]/'selection/results/MOT/evaluation.csv.gz')
ref=pd.read_csv(HERE/'outer/scores.csv.gz').query("split=='test'").set_index(['h','person','seed','arm','step'])
rows=[]
with np.load(HERE/'outer/decisions.npz') as z:
    for h,part in d.groupby('fold'):
        for seed in (9101,9102,9103,9201,9202,9203):
            for n in (900,1200):
                for arm in ('E','P'):
                    a,b=[z[f'fold{h}_{seed}_deep{arm}{w}_{n}'] for w in (50,25)]
                    for person,i in part.groupby('person').indices.items():
                        y=part.y.to_numpy()[i]
                        walk=y==2
                        hi,lo=a[i],b[i]
                        x,t=[np.bincount(6*y+r,minlength=36).reshape(6,6) for r in (hi,lo)]
                        sx,st=x.sum(0)+x.sum(1),t.sum(0)+t.sum(1)
                        f=200*np.mean(x.diagonal()/sx-t.diagonal()/st)
                        actual=[ref.loc[(h,person,seed,'deep'+arm+str(w),n),'F1'] for w in (50,25)]
                        assert abs(f-(actual[0]-actual[1]))<1e-9
                        # Symmetric product rule for per-person macro F1, all directed errors.
                        fee=(100/6)*(x.diagonal()+t.diagonal())/(sx*st)
                        credit=(100/6)*(1/sx+1/st)
                        parts=-(x-t)*((credit-fee)[:,None]+fee[None,:])
                        np.fill_diagonal(parts,0.)
                        assert abs(parts.sum()-f)<1e-10
                        change=lambda cls:int(((hi==cls)&walk).sum()-((lo==cls)&walk).sum())
                        rows.append(dict(h=h,person=person,seed=seed,step=n,arm=arm,F1=f,
                            correct=int((hi==y).sum()-(lo==y).sum()),walk_correct=change(2),
                            reports=change(0),rate=100*change(0)/walk.sum(),points=parts[2,0],
                            walk_to_down=int((walk&(lo==2)&(hi==0)).sum()),
                            down_to_walk=int((walk&(lo==0)&(hi==2)).sum())))
table=pd.DataFrame(rows)
assert len(table)==576
table.to_csv(HERE/'walk.csv.gz',index=False)
rng=np.random.default_rng(22122026)
u=rng.multinomial(24,np.ones(24)/24,size=25000)/24
s=rng.multinomial(6,np.ones(6)/6,size=25000)/6
summary=[]
for n,part in table.groupby('step'):
    data={a:g.drop(columns=['step','arm']).set_index(['h','person','seed']).sort_index() for a,g in part.groupby('arm')}
    data['E-P']=data['E']-data['P']
    for a,g in data.items():
        y=g.points.unstack('seed').values
        lo,hi=np.quantile(((u@y)*s).sum(1),[.025,.975])
        summary.append(dict(step=n,arm=a,F1=g.F1.mean(),rate=g.rate.mean(),points=y.mean(),lo=lo,hi=hi,
                            down=sum(y.mean(1)<-1e-9),**g[['correct','walk_correct','reports','walk_to_down','down_to_walk']].sum().to_dict()))
out=pd.DataFrame(summary)
out.to_csv(HERE/'walk.csv',index=False)
print(out.round(4).to_string(index=False))
