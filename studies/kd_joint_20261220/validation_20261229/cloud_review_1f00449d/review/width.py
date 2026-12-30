"""Cross-width comparisons of selected pipelines. Uses paired subjects, conditioned on trained models."""
from pathlib import Path
import sys, numpy as np, pandas as pd
out=Path(__file__).resolve().parent
path=Path(sys.argv[1])/'results/performance/scores_person_seed.csv.gz' if len(sys.argv)>1 else out/'scores.csv.gz'
a=pd.read_csv(path)
a=a.query('budget=="selected" and ds!="KU"')
b=a.pivot(index=['ds','person','seed'],columns=['width','arm'],values='F1')
assert b.shape==(94*6,22) and not b.isna().any().any()
q=pd.DataFrame({f'sP6-w{k}': b[1,'Prior6']-b[2,k] for k in b.columns.levels[1]})
for w in [1,2]:
    q[f'axis{w}']=b[w,'Prior6']-b[w,'Prior3']
    q[f'P6_Low{w}']=b[w,'Prior6']-b[w,'LowKD']
q['axis_X_width']=q.axis1-q.axis2
q['P6_Low_X_width']=q.P6_Low1-q.P6_Low2
p=q.groupby(['ds','person']).mean()
assert p.shape[0]==94
p.to_csv(out/'width_person.csv')
r=np.random.default_rng(20261230)
def describe(ds,v):
    draws=v.values[r.integers(len(v),size=(20000,len(v)))].mean(1)
    return draws
draws={d:describe(d,v) for d,v in p.groupby(level='ds')}
outrows=[]
for ds,z in list(draws.items())+[('main_equal',np.stack(list(draws.values())).mean(0))]:
    x=p.groupby(level='ds').mean().mean() if ds=='main_equal' else p.loc[ds].mean()
    t=p if ds=='main_equal' else p.loc[ds]
    per_seed=q.groupby('seed').mean() if ds!='main_equal' else q.groupby(['ds','seed']).mean().groupby('seed').mean()
    if ds!='main_equal':per_seed=q.loc[ds].groupby('seed').mean()
    for j,col in enumerate(p.columns):
        outrows.append([ds,col,x[col],*np.quantile(z[:,j],[.025,.975]),(t[col]>1e-9).sum(),(t[col]<-1e-9).sum(),(per_seed[col]>0).sum(),t[col].median(),*np.quantile(t[col],[.1,.9])])
results=pd.DataFrame(outrows,columns='ds contrast mean lo hi positive negative seeds_positive pooled_median pooled_p10 pooled_p90'.split())
results.to_csv(out/'width.csv',index=False)
print(results[results.contrast.isin(['sP6-wLowKD','sP6-wKD','sP6-wPrior3','axis_X_width','P6_Low_X_width'])].iloc[:,:8].round(3).to_string(index=False))
# Sensitivity: omit one subject at a time in the summary only. Do not remove any subject from training.
loo=[]
for ds,sub in p.groupby(level='ds'):
    m=p.groupby(level='ds').mean()
    for (_,person),row in sub.iterrows():
        z=m.mean()+(m.loc[ds]-row)/(3*(len(sub)-1))
        loo.append(dict(ds=ds,person=person,**z.to_dict()))
t=pd.DataFrame(loo)
t.to_csv(out/'width_omit.csv',index=False)
print(t[['sP6-wKD','sP6-wLowKD','axis_X_width','P6_Low1']].agg(['min','max']))
print((t['sP6-wKD']<0).sum())
seq=q.groupby(['ds','seed']).mean().groupby('seed').mean()
seq.to_csv(out/'width_seed.csv')
print(p.loc[t.loc[t['sP6-wKD'].idxmin(), 'ds'],'sP6-wKD'].max(), t.loc[t['sP6-wKD'].idxmin(), 'ds'])
