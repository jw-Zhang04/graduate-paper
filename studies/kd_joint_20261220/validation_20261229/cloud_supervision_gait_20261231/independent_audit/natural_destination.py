import zipfile,io,pathlib,numpy as np,pandas as pd
import os
D=pathlib.Path(os.environ.get('HAR_SUPERVISION_EVIDENCE',pathlib.Path(__file__).resolve().parents[2]/'cloud_supervision_gait_20261231_rerun'/ 'independent_audit'))
Z=pathlib.Path.home()/'Downloads'/'HAR_Gait_23d3fcea.zip'
rng=np.random.default_rng(84221)
def ci(v):
 v=np.asarray(v,float);q=rng.choice(v,(40000,len(v)),replace=True).mean(1);return v.mean(),*np.quantile(q,[.025,.975]),len(v)
p=pd.read_csv(D/'targeting_person.csv').query("ds=='MOT' and mode=='all'").set_index(['pair','person'])
delta=p.loc['walk-up'][['net_pair_excess','net_full_excess','net_third_excess','fix_excess','break_excess']]-p.loc['walk-down'][['net_pair_excess','net_full_excess','net_third_excess','fix_excess','break_excess']]
rows=[]
for m in delta:
 a,b,c,n=ci(delta[m]);rows.append(dict(metric=m,mean=a,lo=b,hi=c,n=n))
pd.DataFrame(rows).to_csv(D/'paired_error_definition.csv',index=False)
out=[]
with zipfile.ZipFile(Z) as z:
 t=pd.read_csv(io.BytesIO(z.read('gait/MOT_arrow.csv.gz')),compression='gzip')
 labs=dict(zip(t.act,t.y));reverse={v:k for k,v in labs.items()}
 for h,u0 in t.groupby('fold'):
  u=u0.reset_index(drop=True)
  for seed in (36101,36102):
   pred=[]
   for arm in ['S3a','S6a']:
    with np.load(io.BytesIO(z.read(f'gait/predictions/MOT_{h}_{seed}_{arm}.npz')),allow_pickle=False) as a:
     pred.append(a['z'][0].argmax(-1))
   for (pid,act),g in u.groupby(['person','act']):
    if act not in ['walk','up','down']:continue
    for target,lab in labs.items():
     ix=g.index.to_numpy()
     out.append(dict(person=pid,seed=seed,act=act,destination=target,delta=100*(np.mean(pred[1][ix]==lab)-np.mean(pred[0][ix]==lab))))
p=pd.DataFrame(out).groupby(['person','act','destination']).delta.mean().reset_index()
p.to_csv(D/'mot_natural_destination_person.csv',index=False)
r=[]
for (act,dest),g in p.groupby(['act','destination']):
 mean,lo,hi,n=ci(g.delta);r.append(dict(act=act,destination=dest,mean=mean,lo=lo,hi=hi,n=n))
q=pd.DataFrame(r);q.to_csv(D/'mot_natural_destination_summary.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
print(q.query("(act=='up' and destination in ['up','down','walk']) or (act=='walk' and destination in ['up','walk']) or (act=='down' and destination in ['down','walk'])").to_string(index=False))
