from pathlib import Path,PurePosixPath
import zipfile,io,hashlib,ast,json,os
import pandas as pd,numpy as np
from sklearn.metrics import f1_score
root=Path(__file__).resolve().parents[2]
src=Path.home()/'Downloads'/'HAR_Supervision_Gait_20261231.zip'
prior=src.with_name('HAR_Gait_23d3fcea.zip')
dest=Path(os.environ.get('HAR_SUPERVISION_AUDIT_OUT',str(root/'cloud_supervision_gait_20261231_rerun')))
assert not dest.exists()
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def read(z,p):return pd.read_csv(io.BytesIO(z.read(p)),compression='gzip' if p.endswith('.gz') else None)
def npz(z,p):return np.load(io.BytesIO(z.read(p)),allow_pickle=False)
arms=['CE','LS10','P3','P6','M3','M6','S3a','S6a']
key=['ds','pair','person','seed','act']
rng=np.random.default_rng(7412026)
def ci(v):
 v=np.asarray(v,float);b=rng.choice(v,(40000,len(v)),replace=True).mean(1);return v.mean(),*np.quantile(b,[.025,.975]),len(v)
def compare(df,ref,keys):
 a=df.set_index(keys).sort_index(); b=ref.set_index(keys).sort_index()
 assert a.index.equals(b.index)
 assert set(b.columns)<=set(a.columns)
 return float(np.max(np.abs(a[b.columns].to_numpy()-b.to_numpy())))
with zipfile.ZipFile(src) as z, zipfile.ZipFile(prior) as old:
 files=z.namelist();assert len(files)==len(set(files))==6
 raw={}
 for f in files:
  p=PurePosixPath(f);assert not p.is_absolute() and '..' not in p.parts and '\\' not in f and ':' not in f
  raw[f]=z.read(f)
  if f.endswith('.py'):ast.parse(raw[f].decode())
 pr=read(old,'gait/probe_predictions.csv.gz')
 records=[]; nat=[]
 for ds in ['AICOS','MOT','WISDM','KU']:
  meta=read(old,'gait/'+ds+'_arrow.csv.gz')
  for h,u0 in meta.groupby('fold'):
   u=u0.reset_index(drop=True).copy();u['idx']=u.index
   t=pr[(pr.ds==ds)&(pr.fold==h)].merge(u[['row','person','act','device','fold','idx','unique','y']],on=['row','person','act','device','fold'],how='left',validate='many_to_one')
   assert len(t)>0 and not t.idx.isna().any() and not t.duplicated(['row','pair']).any()
   labels=dict(zip(u.act,u.y));assert u.groupby('act').y.nunique().max()==1
   idx=t.idx.to_numpy();actual=t.y.to_numpy()
   b=t.pair.str.split('-').str[1].map(labels).to_numpy();a=t.pair.str.split('-').str[0].map(labels).to_numpy()
   truth=(actual==b)
   d3=((t.ADO.to_numpy()>=.5)==truth).astype(float);d6=((t.ADO_G.to_numpy()>=.5)==truth).astype(float)
   d=d6-d3
   for seed in [36101,36102]:
    q=t[['ds','pair','person','act','device','row','unique']].copy();q['seed']=seed
    q['probe3']=d3;q['probe6']=d6;q['addG']=d;q['g_fix']=(d==1).astype(float);q['g_break']=(d==-1).astype(float)
    for arm in arms:
     with npz(old,f'gait/predictions/{ds}_{h}_{seed}_{arm}.npz') as ar:
      logits=ar['z'][0];assert logits.shape==(len(u),len(labels)) and np.isfinite(logits).all()
     scores=logits[idx];pred=logits.argmax(-1)
     k=np.arange(len(scores));gap=scores[k,b]-scores[k,a]
     assert np.all(gap!=0)
     q[arm+'_ba']=((gap>0)==truth).astype(float);q[arm+'_full']=(scores.argmax(-1)==actual).astype(float);q[arm+'_loss']=q[arm+'_ba']-q[arm+'_full']
     assert (q[arm+'_loss']>=0).all()
     for pid,gg in u.groupby('person'):
      nat.append(dict(ds=ds,person=pid,seed=seed,arm=arm,f1=100*f1_score(gg.y,pred[gg.index],labels=list(range(len(labels))),average='macro',zero_division=0)))
    records.append(q)
 x=pd.concat(records,ignore_index=True);assert len(x)==len(pr)*2
 # Reconstruct group-level covariance by separately aggregating each group, not by the cloud's per-row transform.
 rows=[]; extra=[]
 for gk,g in x.groupby(key,sort=True):
  out=dict(zip(key,gk))
  cols=[k for k in g.columns if k in ('probe3','probe6','addG','g_fix','g_break') or any(k==a+'_'+v for a in arms for v in ('ba','full','loss'))]
  for col in cols:out[col]=g[col].mean()
  d=g.addG.to_numpy();e=1-g.P3_ba.to_numpy()
  out.update(on_right=np.mean(d*(1-e)),on_wrong=np.mean(d*e),fix_wrong=np.mean((d>0)*e),break_wrong=np.mean((d<0)*e),null_wrong=d.mean()*e.mean(),excess_wrong=np.mean(d*e)-d.mean()*e.mean())
  for a in ('CE','LS10'):
   ee=1-g[a+'_ba'].to_numpy();out[a+'_on_wrong']=np.mean(d*ee);out[a+'_excess_wrong']=np.mean(d*ee)-d.mean()*ee.mean()
  for a,b in [('P6','P3'),('M6','M3'),('S6a','S3a')]:
   name=a+'-'+b
   for suffix in ('ba','full','loss'):out[name+'_'+suffix]=(g[a+'_'+suffix]-g[b+'_'+suffix]).mean()
   c=(g[a+'_full']-g[b+'_full']).to_numpy()
   for cond,label in [(d>0,'gfix'),(d<0,'gbreak'),(d==0,'gflat')]:out[name+'_'+label]=np.mean(c*cond)
   out[name+'_gfix_excess']=np.mean(c*(d>0))-c.mean()*np.mean(d>0)
  rows.append(out)
  # Extra diagnostic: does apparent targeting come from corrections or avoided breaks?
  # Also evaluate actual all-class mistakes, third-class-only errors, and unique raw windows.
  for mode,v in [('all',g),('dedup',g[g['unique']])]:
   if not len(v):continue
   dd=v.addG.to_numpy();f=(dd>0).astype(float);b=(dd<0).astype(float)
   ee=1-v.P3_ba.to_numpy();ef=1-v.P3_full.to_numpy();et=v.P3_loss.to_numpy()
   def cov(a,b):return np.mean(a*b)-a.mean()*b.mean()
   extra.append(dict(**dict(zip(key,gk)),mode=mode,n=len(v),fix= f.mean(),break_=b.mean(),pair_error=ee.mean(),full_error=ef.mean(),third_error=et.mean(),fix_excess=cov(f,ee),break_excess=cov(b,ee),net_pair_excess=cov(dd,ee),net_full_excess=cov(dd,ef),net_third_excess=cov(dd,et),full_wrong_net=np.mean(dd*ef)))
 group=pd.DataFrame(rows)
 s=group.groupby(['ds','pair','person','seed']).mean(numeric_only=True).reset_index()
 for k in s.columns[4:]:s[k]*=100
 p=s.groupby(['ds','pair','person']).mean(numeric_only=True).reset_index().drop(columns='seed')
 refs=read(z,'results/actions_by_seed_person.csv');refp=read(z,'results/actions_by_person.csv')
 err=compare(s,refs,['ds','pair','person','seed']);errp=compare(p,refp,['ds','pair','person'])
 assert max(err,errp)<1e-9,(err,errp)
 n=pd.DataFrame(nat).groupby(['ds','person','arm']).f1.mean().unstack('arm')
 n=n.loc[n.index.get_level_values('ds')!='KU']
 f=pd.DataFrame({'S6a-P3':n.S6a-n.P3,'P6-P3':n.P6-n.P3,'S6a-P6':n.S6a-n.P6,'S3a-P3':n.S3a-n.P3,'S6a-S3a':n.S6a-n.S3a,'interaction':(n.S6a-n.P6)-(n.S3a-n.P3)}).reset_index()
 ferr=compare(f,read(z,'results/f1_by_person.csv'),['ds','person']);assert ferr<2e-6
 # Aggregate all per-person cloud metrics independently, validate means, bootstrap intervals independently.
 summary=read(z,'results/summary.csv');stat=[]
 for (ds,pair),g in p.groupby(['ds','pair']):
  for col in g.columns[3:]:
   m,lo,hi,nn=ci(g[col]);stat.append(dict(ds=ds,pair=pair,measure=col,mean=m,lo=lo,hi=hi,n=nn))
 mot=p[p.ds=='MOT'].set_index(['pair','person']);g=mot.loc['walk-up'].drop(columns='ds')-mot.loc['walk-down'].drop(columns='ds')
 for col in g:
  m,lo,hi,nn=ci(g[col]);stat.append(dict(ds='MOT',pair='walk-up minus walk-down',measure=col,mean=m,lo=lo,hi=hi,n=nn))
 for ds,g in f.groupby('ds'):
  for col in g.columns[2:]:
   m,lo,hi,nn=ci(g[col]);stat.append(dict(ds=ds,pair='macro_F1',measure=col,mean=m,lo=lo,hi=hi,n=nn))
 for col in f.columns[2:]:
  values=[g[col].to_numpy() for _,g in f.groupby('ds')]
  b=np.mean([rng.choice(g,(40000,len(g)),replace=True).mean(1) for g in values],axis=0)
  stat.append(dict(ds='main3',pair='macro_F1',measure=col,mean=np.mean([v.mean() for v in values]),lo=np.quantile(b,.025),hi=np.quantile(b,.975),n=sum(map(len,values))))
 st=pd.DataFrame(stat)
 a=st.merge(summary,on=['ds','pair','measure'],validate='one_to_one',suffixes=('_local','_cloud'))
 serr=(a.mean_local-a.mean_cloud).abs().max();assert len(a)==len(summary)==len(st)==684 and serr<1e-7,serr
 e=pd.DataFrame(extra)
 # require both true classes per person/seed; don't silently average single class if unique support missing
 e=e[e.groupby(['ds','pair','person','seed','mode']).act.transform('nunique')==2]
 e=e.groupby(['ds','pair','person','mode','seed']).mean(numeric_only=True).reset_index().groupby(['ds','pair','person','mode']).mean(numeric_only=True).reset_index()
 ecols=[c for c in e.columns if c not in ('ds','pair','person','mode','seed','n')]
 for col in ecols:e[col]*=100
 ex=[]
 for (ds,pair,mode),g in e.groupby(['ds','pair','mode']):
  for col in ecols:
   m,lo,hi,nn=ci(g[col]);ex.append(dict(ds=ds,pair=pair,mode=mode,measure=col,mean=m,lo=lo,hi=hi,n=nn))
 ex=pd.DataFrame(ex)
 # write verified artifacts only
 dest.mkdir();cloud=dest/'cloud_original';cloud.mkdir();out=dest/'independent_audit';out.mkdir()
 for name,b in raw.items():
  pp=cloud/PurePosixPath(name);pp.parent.mkdir(parents=True,exist_ok=True);pp.write_bytes(b);assert pp.read_bytes()==b
 st.to_csv(out/'recomputed_summary.csv',index=False); ex.to_csv(out/'targeting_sensitivity.csv',index=False);e.to_csv(out/'targeting_person.csv',index=False)
 receipt=dict(source_sha256=sha(src),prior_sha256=sha(prior),members=len(files),member_sha256={name:hashlib.sha256(b).hexdigest() for name,b in raw.items()},pair_window_records=len(pr),distinct_rows=int(pr[['ds','row']].drop_duplicates().shape[0]),seed_pair_window_records=len(x),person_seed_pair_records=len(s),person_pair_records=len(p),macro_f1_persons=len(f),summary_means=len(a),max_seed_person_error_pp=err,max_person_error_pp=errp,max_f1_error_pp=ferr,max_summary_mean_error_pp=serr)
 (out/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
 print(json.dumps(receipt,indent=2))
 print(st.query("ds=='MOT' and pair=='walk-up' and measure in ['addG','on_wrong','excess_wrong','CE_excess_wrong','LS10_excess_wrong','S6a-S3a_full','S6a-S3a_gfix','S6a-S3a_gfix_excess']").to_string(index=False))
 print(ex.query("ds=='MOT' and pair in ['walk-up','walk-down'] and measure in ['fix_excess','break_excess','net_pair_excess','net_full_excess','net_third_excess']").to_string(index=False))
