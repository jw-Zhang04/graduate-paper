import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd,zipfile,io,hashlib,json,itertools
from pathlib import Path
B=Path.cwd();D=B/'natural_boundary_20261230';S=D/'deliverable/06_static_recipient_probe/source';R=D/'results'
L={'MOT':['down','up','walk','run','stand','sit'],'KU':['down','up','walk','run','stand','sit'],'AICOS':['walk','run','up','down','sit','stand'],'WISDM':['walk','run','stairs','sit','stand']}
p=pd.read_csv(D/'frozen_pairs/pair_ledger.csv.gz').reset_index(names='pairid')
s=pd.read_csv(R/'pair_scores.csv.gz')
t=p.merge(s,on=['pairid','ds','person','classpair','mode','close','gyro_high'],validate='one_to_many')
assert len(p)==48463 and len(s)==len(t)==678482 and not s.duplicated(['pairid','seed','arm']).any() and s.groupby('pairid').size().eq(14).all()
assert set(s.seed)=={24101,24102} and set(s.arm)=={'LS10','M3','M6','P3','P6','S3','S6'}
keys=['ds','person','device','fold','classpair','mode']
q=pd.concat([p[keys+['i']].rename(columns={'i':'row'}),p[keys+['j']].rename(columns={'j':'row'})]);assert not q.duplicated(keys+['row']).any()
th=pd.read_csv(D/'frozen_pairs/source_thresholds.csv')
z=p.merge(th,on=['ds','fold','classpair'],validate='many_to_one');np.testing.assert_allclose(z.distance_threshold,z.close_threshold,rtol=1e-12,atol=1e-12);np.testing.assert_array_equal(z.close,z.distance<=z.close_threshold)
coverage=p.groupby(['ds','fold','classpair','mode']).agg(pairs=('pairid','size'),people=('person','nunique'))
near=p[p.close].groupby(['ds','fold','classpair','mode']).agg(close_pairs=('pairid','size'),close_people=('person','nunique'))
gyro=p[p.gyro_high.notna()].groupby(['ds','fold','classpair','mode']).agg(gyro_pairs=('pairid','size'))
ref=coverage.join(near).join(gyro).fillna(0).sort_index()
test=pd.read_csv(D/'frozen_pairs/coverage.csv').set_index(['ds','fold','classpair','mode']).sort_index()
np.testing.assert_array_equal(ref[test.columns],test)
distance_error=0.;margin_error=0.;manifest_n={};nearcounts={}
for ds in L:
 a=p[p.ds==ds];e=pd.read_csv(S/f'{ds}_eval_source_rows.csv.gz');train=pd.read_csv(S/f'{ds}_train_source_rows.csv.gz')
 manifest_n[ds]=int(e.person.nunique())
 for label,idx in [('i',a.i),('j',a.j)]:
  np.testing.assert_array_equal(e.iloc[idx].manifest_row,a['id_'+label]);np.testing.assert_array_equal(e.iloc[idx].person,a.person);np.testing.assert_array_equal(e.iloc[idx].fold,a.fold);np.testing.assert_array_equal(e.iloc[idx].y,a['y_'+label])
  if ds=='AICOS':np.testing.assert_array_equal(e.iloc[idx].name.str.split('/').str[-1],a.device)
 same_a=a['mode'].eq('same_a');same_b=a['mode'].eq('same_b');np.testing.assert_array_equal(a.y_i,np.where(same_b,a.b,a.a));np.testing.assert_array_equal(a.y_j,np.where(same_a,a.a,a.b))
 # exact distances independent from original cdist and matching implementation
 X=np.load(D/f'work/static_probe/{ds}_e.npy',mmap_mode='r')
 for aa in np.array_split(a.index.to_numpy(),max(1,len(a)//512)):
  aa=p.loc[aa];dx=X[aa.i].astype(float)-X[aa.j].astype(float);dd=np.sqrt(np.mean(dx*dx,axis=(1,2)));distance_error=max(distance_error,float(np.max(abs(dd-aa.distance))))
 assert distance_error<1e-10
 if ds in ('WISDM','KU'):assert a.gyro_distance.isna().all()
 else:
  ra=np.load(D/'work/teacher_xai/MOT_source.npy').transpose(0,2,1) if ds=='MOT' else np.load(D/'work/pms17/AICOS_raw_train_6.npy')
  rms=np.log(np.sqrt(np.mean(ra[:,:,3:].astype(float)**2,axis=(1,2)))+1e-12)
  idx=train.set_index('manifest_row').index.get_indexer(e.paired_row)
  log=np.where(e.paired_row>=0,rms[idx],np.nan)
  np.testing.assert_allclose(a.gyro_distance,abs(log[a.i]-log[a.j]),atol=1e-10,rtol=1e-10)
  valid=a.gyro_distance.notna();np.testing.assert_array_equal(a.loc[valid,'gyro_high'],(a.loc[valid,'gyro_distance']>=a.loc[valid,'gyro_threshold']).astype(int))
 zf=zipfile.ZipFile(B/('HAR07_full.zip' if ds in ['KU','MOT'] else 'HAR17_full.zip'));pre=zf.namelist()[0].split('/')[0]
 for fold in (1,2,3):
  f=e[e.fold==fold];assert set(f.person).isdisjoint(train[train.fold!=fold].person)
  lane='T'+''.join(str(k) for k in (1,2,3) if k!=fold)+f'_V{fold}'
  for seed in (24101,24102):
   stem=f'{pre}/endpoints/{ds}_{lane}_s{seed}'
   with np.load(io.BytesIO(zf.read(stem+'/all_source_validation_logits.npz')),allow_pickle=False) as ep:
    np.testing.assert_array_equal(ep['person'],f.person);np.testing.assert_array_equal(ep['y'],f.y);np.testing.assert_array_equal(ep['native_eval_row'],f.manifest_row)
    for arm in ('LS10','M3','M6','P3','P6','S3','S6'):
     rr=t[(t.ds==ds)&(t.fold==fold)&(t.seed==seed)&(t.arm==arm)]
     j=f.index.get_indexer(rr.i);k=f.index.get_indexer(rr.j);assert min(j.min(),k.min())>=0
     logits=ep[arm].astype(float);u=logits[j];v=logits[k];idx=np.arange(len(rr));mi=u[idx,rr.a]-u[idx,rr.b];mj=v[idx,rr.a]-v[idx,rr.b]
     margin_error=max(margin_error,float(max(abs(mi-rr.margin_i).max(),abs(mj-rr.margin_j).max())))
     np.testing.assert_allclose(mi,rr.margin_i,rtol=1e-9,atol=1e-10);np.testing.assert_allclose(mj,rr.margin_j,rtol=1e-9,atol=1e-10)
     pi=u.argmax(1);pj=v.argmax(1)
     for key,val in dict(rank=(mi>mj)+.5*(mi==mj),split=(mi>0)&(mj<0),reverse=(mi<0)&(mj>0),both=(pi==rr.y_i)&(pj==rr.y_j),end_i=pi==rr.y_i,end_j=pj==rr.y_j,pred_flip=pi!=pj,sign_flip=(mi*mj)<0,multiclass_pred_i=pi,multiclass_pred_j=pj).items():np.testing.assert_array_equal(rr[key],val)
 nearcounts[ds]={'pairs_near':int(sum(a['mode']=='near')),'pairs_nearclose':int(sum((a['mode']=='near')&a.close)),'people_nearclose':int(a[(a['mode']=='near')&a.close].person.nunique())}
# reconstruct all point estimates directly from pair-score rows and bootstrap all primary rank/split/both comparisons
MET=['rank','split','reverse','both','end_i','end_j','pred_flip','sign_flip']
m=s.assign(scope=s['mode']);near=m[m['mode']=='near'];m=pd.concat([m,near[near.close].assign(scope='near_close'),near[~near.close].assign(scope='near_notclose')],ignore_index=True)
abs_seed=m.groupby(['ds','person','classpair','scope','arm','seed'])[MET].mean()
rseed=pd.read_csv(R/'absolute_person_seed.csv.gz').set_index(abs_seed.index.names).sort_index();np.testing.assert_allclose(abs_seed.sort_index(),rseed[MET],atol=1e-12,rtol=0)
w=abs_seed.groupby(['ds','person','classpair','scope','arm']).mean().unstack()
contrasts=pd.read_csv(R/'person_classpair_contrasts.csv.gz')
comparisons=contrasts.contrast.unique();out=[]
for c in comparisons:
 if c=='axis_allocation_interaction':v=w.xs('S6',level='arm',axis=1)-w.xs('M6',level='arm',axis=1)-w.xs('S3',level='arm',axis=1)+w.xs('M3',level='arm',axis=1)
 elif c=='axis_mass_interaction':v=w.xs('M6',level='arm',axis=1)-w.xs('P6',level='arm',axis=1)-w.xs('M3',level='arm',axis=1)+w.xs('P3',level='arm',axis=1)
 else:
  a,b=c.split('-');v=w.xs(a,level='arm',axis=1)-w.xs(b,level='arm',axis=1)
 ref=contrasts[contrasts.contrast==c].set_index(v.index.names).sort_index();np.testing.assert_allclose(v.sort_index(),ref[MET],atol=2e-11,rtol=0)
 out.append(v.assign(contrast=c).reset_index())
p1=pd.concat(out).groupby(['ds','person','scope','contrast'])[MET].mean()
p2=pd.read_csv(R/'person_contrasts.csv.gz').set_index(p1.index.names).sort_index();np.testing.assert_allclose(p1.sort_index(),p2[MET],atol=2e-11,rtol=0)
# check all reported bootstraps, plus independent random streams for 3 dataset average.
boot=pd.read_csv(R/'bootstrap.csv')
orig_err=0.;checks=[];ncheck=0
for (scope,c),g in p1.reset_index().groupby(['scope','contrast']):
 main=[];ind=[];point=[];people=0
 rng_ind=np.random.default_rng(20261230)
 for ds,gg in g.groupby('ds'):
  x=gg[MET].to_numpy();rng=np.random.default_rng(20261230)
  draws=x[rng.integers(len(x),size=(5000,len(x)))].mean(1);b=boot[(boot.scope==scope)&(boot.contrast==c)&(boot.dataset==ds)].set_index('metric').loc[MET]
  assert b.n_people.eq(len(x)).all()
  orig_err=max(orig_err,float(abs(b['mean']-x.mean(0)).max()),float(abs(b.lo-np.quantile(draws,.025,axis=0)).max()),float(abs(b.hi-np.quantile(draws,.975,axis=0)).max()));ncheck+=len(MET)
  if ds!='KU':
   main.append(draws);point.append(x.mean(0));ind.append(x[rng_ind.integers(len(x),size=(5000,len(x)))].mean(1));people+=len(x)
 draws=np.mean(main,axis=0);drawalt=np.mean(ind,axis=0);b=boot[(boot.scope==scope)&(boot.contrast==c)&(boot.dataset=='main_equal')].set_index('metric').loc[MET];assert b.n_people.eq(people).all()
 orig_err=max(orig_err,float(abs(b['mean']-np.mean(point,0)).max()),float(abs(b.lo-np.quantile(draws,.025,axis=0)).max()),float(abs(b.hi-np.quantile(draws,.975,axis=0)).max()));ncheck+=len(MET)
 if scope=='near_close' and c in ('S6-M6','M6-P6','axis_allocation_interaction','axis_mass_interaction','M6-LS10'):
  for metric in ['split','rank','both']:
   j=MET.index(metric);checks.append(dict(metric=metric,contrast=c,point=float(b.loc[metric,'mean']),orig_lo=float(b.loc[metric,'lo']),orig_hi=float(b.loc[metric,'hi']),indep_lo=float(np.quantile(drawalt[:,j],.025)),indep_hi=float(np.quantile(drawalt[:,j],.975))))
assert orig_err<1e-10
print(json.dumps(dict(pairs=len(p),rows=len(s),person_counts=manifest_n,near_counts=nearcounts,all_pair_distance_error=distance_error,max_csv_margin_error=margin_error,n_bootstrap_rows=ncheck,bootstrap_recalc_error=orig_err,independent_library_bootstrap_sensitivity=checks),indent=2))
