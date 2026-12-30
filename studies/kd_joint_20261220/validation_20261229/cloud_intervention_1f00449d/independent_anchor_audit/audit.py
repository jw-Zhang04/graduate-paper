from pathlib import Path
import zipfile, io, hashlib
import numpy as np,pandas as pd
from scipy.special import logsumexp
from scipy.stats import rankdata
import argparse,json
ap=argparse.ArgumentParser();ap.add_argument('--zip',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
args=ap.parse_args();P=args.zip;OUT=args.out
assert not OUT.exists()
assert hashlib.sha256(P.read_bytes()).hexdigest()=='50ee374b151d27acb4c17217932b5278b89b89742981a60242affeb76c08b6e8'
R='investigation/results/runs/'
arms=['P3','P6','M3','M6','Plus','Minus']
contrasts=[('Plus','Minus'),('Plus','P6'),('Minus','P6'),('Plus','P3'),('P6','P3'),('M6','M3')]
rows=[];strata=[];counts=[];maxerr=0
with zipfile.ZipFile(P) as z:
 truth=pd.read_csv(z.open('investigation/results/person_level.csv')).set_index(['ds','h','person','seed','arm'])
 for ds in ['AICOS','MOT','WISDM','KU']:
  for fold in range(1,4):
   stem=f'{ds}_{fold}'
   des=pd.read_csv(z.open(R+stem+'.csv')).iloc[0]
   i,j,a,b=map(int,[des.i,des.j,des.a,des.b])
   with np.load(io.BytesIO(z.read(R+stem+'.npz')),allow_pickle=False) as d:
    y=d['y'];u=d['subject']; ids=d['eval_idx'];k=len(d['pi'])
   assert np.unique(ids).size==len(ids)
   for seed in [36101,36102]:
    L={}
    for arm in arms:
     with np.load(io.BytesIO(z.read(R+f'{stem}_{seed}_{arm}.npz')),allow_pickle=False) as f:
      L[arm]=f['logits'].astype(float)
      assert f['loss'].shape==(450,) and L[arm].shape==(len(y),k) and np.isfinite(L[arm]).all()
    for person in np.unique(u):
     take=u==person; yy=y[take];N=len(yy); ar=np.arange(N); z0=L['P6'][take]; ref=z0.argmax(1)
     assert np.unique(yy).size==k
     orig={q:L[q][take] for q in arms}
     levels={}
     for arm,w in orig.items():
      pred=w.argmax(1); cm=np.bincount(yy*k+pred,minlength=k*k).reshape(k,k)
      f1=np.mean(200*cm.diagonal()/(cm.sum(0)+cm.sum(1)));acc=100*np.mean(pred==yy)
      nll=np.mean(logsumexp(w,axis=1)-w[ar,yy])
      d=w[:,a]-w[:,b]; t1=d[yy==i];t2=d[yy==j];H=t1.mean()-t2.mean()
      auc=100*(rankdata(np.r_[t1,t2])[:len(t1)].sum()-len(t1)*(len(t1)+1)/2)/(len(t1)*len(t2))
      t=truth.loc[(ds,fold,person,seed,arm)]
      maxerr=max(maxerr,max(abs(f1-t.F1),abs(H-t.H),abs(auc-t.auc),abs(nll-t.NLL)))
      levels[arm]=np.array([f1,acc,nll,H,auc])
     for plus,minus in contrasts:
      v=levels[plus]-levels[minus];rows.append(dict(ds=ds,fold=fold,person=int(person),seed=seed,contrast=plus+'-'+minus,**dict(zip(['F1','acc','NLL','H','AUC'],v))))
     # Baseline P6 strata: solely baseline P6 predictions and within-true-class margin ranking.
     target=np.isin(yy,[i,j]); predp=orig['Plus'].argmax(1); predm=orig['Minus'].argmax(1)
     d=(orig['Plus'][:,a]-orig['Plus'][:,b])-(orig['Minus'][:,a]-orig['Minus'][:,b])
     wrong=z0.copy();wrong[ar,yy]=-np.inf;second=wrong.argmax(1); m=z0[ar,yy]-wrong.max(1)
     hard=np.zeros(N,bool)
     for cls in [i,j]:
      ix=np.where(yy==cls)[0]; q=np.argsort(m[ix],kind='stable'); hard[ix[q[:max(1,int(np.ceil(len(ix)/4)))]]]=True
     for group,mask in [('P6_correct',ref==yy),('P6_wrong',ref!=yy),('P6_ab_top_wrong',np.isin(second,[a,b])),('P6_other_top_wrong',~np.isin(second,[a,b])),('P6_bottom_margin_quartile',hard),('P6_top_3_margin_quartiles',~hard)]:
      # Each class i/j uses its full denominator. Additive contributions sum back to H.
      w=(yy==i)/np.sum(yy==i)-(yy==j)/np.sum(yy==j)
      wt=((yy==i)/np.sum(yy==i)+(yy==j)/np.sum(yy==j))/2
      contribution=np.sum(w*d*mask)
      support=np.sum(wt*mask)
      actual=np.sum(wt*((predp==yy).astype(float)-(predm==yy).astype(float))*mask)*100
      change=np.sum(wt*(predp!=predm)*mask)*100
      # Within-stratum H only if both class supports exist; descriptive.
      ix=(yy==i)&mask;jx=(yy==j)&mask
      within=d[ix].mean()-d[jx].mean() if ix.any() and jx.any() else np.nan
      strata.append(dict(ds=ds,fold=fold,person=int(person),seed=seed,group=group,H_contrib=contribution,support=support,acc_contrib_pp=actual,changed_contrib_pp=change,conditional_H=within,supported=bool(ix.any() and jx.any())))
     assert abs(sum(v['H_contrib'] for v in strata[-6:-4])-(levels['Plus'][3]-levels['Minus'][3]))<1e-10
     counts.append(dict(ds=ds,fold=fold,person=int(person),seed=seed,n=N))
df=pd.DataFrame(rows);ss=pd.DataFrame(strata);c=pd.DataFrame(counts)
assert len(df)==83*2*6 and c.n.sum()==31024*2 and maxerr<1e-9
p=df.groupby(['ds','person','contrast'])[['F1','acc','NLL','H','AUC']].mean().reset_index()
s=ss.groupby(['ds','person','group'])[['H_contrib','support','acc_contrib_pp','changed_contrib_pp','conditional_H','supported']].mean().reset_index()
metrics=['F1','acc','NLL','H','AUC']
R=[]
for contrast,g in p.groupby('contrast'):
 B=[];means=[]
 for num,(ds,x) in enumerate(g.groupby('ds')):
  mat=x[metrics].to_numpy();rng=np.random.default_rng(np.random.SeedSequence([20261230,num,431]));bb=mat[rng.integers(len(x),size=(10000,len(x)))].mean(1)
  if ds!='KU':B.append(bb);means.append(mat.mean(0))
  for m,jj in zip(metrics,range(len(metrics))):R.append(dict(contrast=contrast,ds=ds,metric=m,mean=mat[:,jj].mean(),lo=np.quantile(bb[:,jj],.025),hi=np.quantile(bb[:,jj],.975)))
 B=np.mean(B,axis=0);mu=np.mean(means,axis=0)
 for jj,m in enumerate(metrics):R.append(dict(contrast=contrast,ds='main',metric=m,mean=mu[jj],lo=np.quantile(B[:,jj],.025),hi=np.quantile(B[:,jj],.975)))
rr=pd.DataFrame(R);main=rr.query("ds=='main'")
print('QA',len(df),'person-seed contrasts 6; replay max',maxerr)
print(main.to_string(index=False))
print('stratified person, seed and library equal:')
l=s.groupby(['ds','group']).mean(numeric_only=True).reset_index()
mainstr=l[l.ds!='KU'].groupby('group').mean(numeric_only=True)
print(mainstr.to_string())
print(l[['ds','group','H_contrib','support','acc_contrib_pp','changed_contrib_pp']].to_string(index=False))

ssum=[];rstat=[]
for group,g in s.groupby('group'):
 B=[];means=[]
 for num,(ds,x) in enumerate(g.groupby('ds')):
  if ds=='KU':continue
  met=['H_contrib','support','acc_contrib_pp','changed_contrib_pp']
  a=x[met].to_numpy();rng=np.random.default_rng(np.random.SeedSequence([20261230,num,438]));bb=a[rng.integers(len(a),size=(10000,len(a)))].mean(1);B.append(bb);means.append(a.mean(0))
 m=np.mean(means,axis=0);bb=np.mean(B,axis=0)
 for jj,name in enumerate(met):ssum.append(dict(group=group,metric=name,mean=m[jj],lo=np.quantile(bb[:,jj],.025),hi=np.quantile(bb[:,jj],.975)))
si=pd.DataFrame(ssum)
print('strata intervals');print(si.to_string(index=False))

OUT.mkdir(parents=False,exist_ok=False)
p.to_csv(OUT/'person_anchor.csv',index=False)
s.to_csv(OUT/'strata_person.csv',index=False)
rr.to_csv(OUT/'anchor_intervals.csv',index=False)
si.to_csv(OUT/'strata_intervals.csv',index=False)
l.drop(columns='person',errors='ignore').to_csv(OUT/'strata_library.csv',index=False)
(OUT/'receipt.json').write_text(json.dumps(dict(zip_sha256=hashlib.sha256(P.read_bytes()).hexdigest(),source_windows=31024,people=83,model_endpoints=144,paired_person_seed_contrasts=len(df),max_saved_metric_error=maxerr,new_training=0,bootstrap=10000),indent=2),encoding='utf-8')
