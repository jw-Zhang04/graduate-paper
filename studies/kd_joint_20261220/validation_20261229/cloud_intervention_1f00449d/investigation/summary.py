"""Extra tables used for the discussion. All seed combinations remain paired within a person."""
from prepare import *
a=pd.read_csv(OUT/'person_level.csv')
assert len(a)==996
def macro(t,cols,group=()):
    q=t.groupby(['ds',*group])[cols].mean().reset_index()
    b=q[q.ds!='KU']
    overall=b.groupby(list(group))[cols].mean().reset_index() if group else b[cols].mean().to_frame().T
    return pd.concat([q,overall.assign(ds='main')])
s=macro(a,['F1','acc','NLL','auc','true_auc','H','ij_top1','ab_top1'],['arm'])
s.to_csv(OUT/'all_readouts.csv',index=False)
print(s[s.ds=='main'].round(4).to_string(index=False))
v=pd.read_csv(OUT/'seed_control.csv')
q=[]
for ds,t in list(v.groupby('ds'))+[('main',v[v.ds!='KU'])]:
    q.append(dict(ds=ds,n=len(t),both_positive=((t.H1>0)&(t.H2>0)).sum(),positive_avg=(t.H1+t.H2>0).sum(),positive1=(t.H1>0).sum(),positive2=(t.H2>0).sum()))
pd.DataFrame(q).to_csv(OUT/'stable.csv',index=False)
f=pd.read_csv(OUT/'frozen_person.csv')
f=f.groupby(['ds','person']).mean(numeric_only=True).reset_index()
rng=np.random.default_rng(611107)
stats=[]
for name in ['H','auc','true_auc','F1','acc']:
    means=[];draws=[]
    for ds,t in f[f.ds!='KU'].groupby('ds'):
        a=t[name].values
        means.append(a.mean());draws.append(a[rng.integers(len(a),size=(10000,len(a)))].mean(1))
    stats.append(dict(metric=name,mean=np.mean(means),lo=np.quantile(np.mean(draws,0),.025),hi=np.quantile(np.mean(draws,0),.975)))
pd.DataFrame(stats).to_csv(OUT/'frozen_main_ci.csv',index=False)
p=pd.read_csv(OUT/'pair_index.csv.gz')
p.groupby(['ds','close']).agg(pairs=('person','size'),subjects=('person','nunique')).to_csv(OUT/'pair_counts.csv')
print(pd.DataFrame(q).to_string(index=False))
print(pd.DataFrame(stats).round(4).to_string(index=False))
