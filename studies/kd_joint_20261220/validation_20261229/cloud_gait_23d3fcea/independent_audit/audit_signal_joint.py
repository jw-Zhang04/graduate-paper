import os, io, zipfile, pathlib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
P=pathlib.Path.home()/'Downloads'/'HAR_Gait_23d3fcea.zip'
D=pathlib.Path(os.environ.get('HAR_AUDIT_EVIDENCE',pathlib.Path(__file__).resolve().parents[2]/'cloud_gait_23d3fcea_rerun'/ 'independent_audit'))
assert D.is_dir()
rng=np.random.default_rng(86731)
def ci(v):
 v=np.asarray(v,float);q=rng.choice(v,(40000,len(v)),replace=True).mean(1);return v.mean(),*np.quantile(q,[.025,.975]),len(v),int(sum(v>0))
def read(z,f):return pd.read_csv(io.BytesIO(z.read('gait/'+f)),compression='gzip' if f.endswith('.gz') else None)
def arr(z,f):return np.load(io.BytesIO(z.read('gait/'+f)),allow_pickle=False)
with zipfile.ZipFile(P) as z:
 rows=[]; err=0; nmetrics=0
 t=read(z,'probe_predictions.csv.gz'); ref=read(z,'probe_detail.csv').set_index(['ds','person','pair'])
 for (ds,pair,pid),g in t.groupby(['ds','pair','person']):
  y=(g.act==pair.split('-')[1]).to_numpy()
  m={}
  for k in ['AD','AG','ADO','AGO','ADO_G','AD_abs','O']:
   p=g[k].to_numpy();v=50*((p[y]>=.5).mean()+(p[~y]<.5).mean());auc=100*roc_auc_score(y,p)
   rr=ref.loc[(ds,pid,pair)]
   err=max(err,abs(v-rr[k]),abs(auc-rr[k+'_auc']))
   m[k]=v;nmetrics+=2
  rows.append(dict(ds=ds,pair=pair,person=pid,**m,original=m['AG']-m['AD'],plus_odd=m['AGO']-m['ADO'],interaction=(m['AGO']-m['ADO'])-(m['AG']-m['AD']),gain_D=m['ADO']-m['AD'],add_G=m['ADO_G']-m['ADO'],odd_v_abs=m['ADO']-m['AD_abs']))
 assert err<1e-5,err
 stats=[]
 for (ds,pair),g in pd.DataFrame(rows).groupby(['ds','pair']):
  for k in ('AD','AG','ADO','AGO','ADO_G','AD_abs','O','original','plus_odd','interaction','gain_D','add_G','odd_v_abs'):
   mean,lo,hi,n,pos=ci(g[k]);stats.append(dict(ds=ds,pair=pair,metric=k,mean=mean,lo=lo,hi=hi,n=n,positive=pos))
 common=[]; classes=['P3','P6','M3','M6','CE','LS10','S3a','S6a']
 for ds in ['AICOS','MOT','WISDM','KU']:
  t=read(z,ds+'_arrow.csv.gz'); names=t.groupby('y').act.first().sort_index().tolist(); w=names.index('walk'); d=names.index('stairs' if ds=='WISDM' else 'down')
  for h in [1,2,3]:
   u=t[t.fold==h].reset_index(drop=True)
   for seed in [36101,36102]:
    preds=[]
    for arm in classes:
     with arr(z,f'predictions/{ds}_{h}_{seed}_{arm}.npz') as a: preds.append(a['z'].argmax(-1))
    pred=np.stack(preds); fw=(pred[:,0]==w); bw=(pred[:,1]==d)
    for pid,g in u[u.y==w].groupby('person'):
     ix=g.index.to_numpy(); f=fw[:,ix].all(axis=0);b=bw[:,ix].all(axis=0)
     common.append(dict(ds=ds,person=pid,seed=seed,n_windows=len(ix),all_forward=100*f.mean(),joint=100*(f&b).mean(),conditional=100*b[f].mean() if f.any() else np.nan,ce_p3_joint=100*(fw[[0,4]][:,ix].all(axis=0)&bw[[0,4]][:,ix].all(axis=0)).mean()))
 person=pd.DataFrame(common).groupby(['ds','person'])[['all_forward','joint','conditional','ce_p3_joint']].mean().reset_index()
 summary=[]
 for ds,g in person.groupby('ds'):
  for k in ['all_forward','joint','conditional','ce_p3_joint']:
   m,lo,hi,n,pos=ci(g[k].dropna());summary.append(dict(ds=ds,metric=k,mean=m,lo=lo,hi=hi,n=n))
 pd.DataFrame(rows).to_csv(D/'physical_probe_person.csv',index=False)
 pd.DataFrame(stats).to_csv(D/'physical_probe_intervals.csv',index=False)
 person.to_csv(D/'all_arms_joint_person.csv',index=False)
 pd.DataFrame(summary).to_csv(D/'all_arms_joint_summary.csv',index=False)
 print('physical',len(rows),nmetrics,err)
 print(pd.DataFrame(stats).query("ds=='AICOS' and pair=='walk-down' and metric in ['original','plus_odd','interaction','gain_D','add_G','odd_v_abs']").to_string(index=False))
 print(pd.DataFrame(summary).to_string(index=False))
