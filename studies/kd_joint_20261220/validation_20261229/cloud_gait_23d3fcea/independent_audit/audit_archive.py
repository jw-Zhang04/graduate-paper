from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import os, csv, hashlib, ast, io, numpy as np, pandas as pd, re, collections, json
from sklearn.metrics import f1_score, roc_auc_score
ROOT=Path(__file__).resolve().parents[5]
SRC=Path.home()/'Downloads'/'HAR_Gait_23d3fcea.zip'
PRIOR=SRC.with_name('HAR_Intervention_1f00449d.zip')
DST=Path(os.environ.get('HAR_AUDIT_OUTPUT',str(ROOT/'studies/kd_joint_20261220/validation_20261229/cloud_gait_23d3fcea_rerun')))
assert not DST.exists()
def sha(p): return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def npz(z,name): return np.load(io.BytesIO(z.read(name)),allow_pickle=False)
def table(z,name): return pd.read_csv(io.BytesIO(z.read('gait/'+name)),compression='gzip' if name.endswith('.gz') else None,keep_default_na=False)
def save(rows,name): pd.DataFrame(rows).to_csv(DST/'independent_audit'/name,index=False)
with ZipFile(SRC) as new, ZipFile(PRIOR) as old:
 files=new.namelist()
 assert len(set(files))==len(files)==508
 for f in files:
  pp=PurePosixPath(f); assert not pp.is_absolute() and '..' not in pp.parts and '\\' not in f and ':' not in f, f
 expected=dict((line.split(maxsplit=1)[1].strip(),line.split(maxsplit=1)[0]) for line in new.read('SHA256SUMS.txt').decode().splitlines() if line.strip())
 assert set(expected)==set(files)-{'SHA256SUMS.txt'}
 records=[]; selected={}
 for f in files:
  b=new.read(f); h=hashlib.sha256(b).hexdigest()
  if f in expected: assert h==expected[f],f
  ext=PurePosixPath(f).suffix
  keep=ext in ('.md','.py','.csv','.txt')
  if ext=='.py': ast.parse(b.decode('utf-8-sig'))
  if keep: selected[f]=b
  records.append(dict(path=f,bytes=len(b),sha256=h,retained=keep,reason='research source/table' if keep else 'original ZIP retains weight or detailed prediction/record; not duplicated'))
 # verify old design / new label alignment, new and old logits, rerun native F1, phase and direction.
 source_rows=[]; native=[]; dirrows=[]; phases=[]; max_d=0.; max_f=0.; align=0; max_phase=0.; replay=[]
 refnat=table(new,'natural_detail.csv').set_index(['ds','h','seed','arm','person'])
 refdir=table(new,'direction_detail.csv').set_index(['ds','h','seed','arm','person','act'])
 refphase=table(new,'phase_detail.csv').set_index(['ds','h','seed','arm','person','act','condition'])
 for ds in ('AICOS','MOT','WISDM','KU'):
  t=table(new,ds+'_arrow.csv.gz')
  assert len(t)==t.row.nunique() and set(t.fold)=={1,2,3}
  assert t.groupby('person').fold.nunique().max()==1
  names=t.groupby('y').act.first().sort_index().tolist()
  assert t.groupby('y').act.nunique().max()==1
  dest=names.index('stairs' if ds=='WISDM' else 'down')
  source_rows.append(dict(ds=ds,people=t.person.nunique(),windows=len(t),classes=' '.join(names)))
  for h in (1,2,3):
   u=t[t.fold==h].reset_index(drop=True)
   with npz(old,f'investigation/results/runs/{ds}_{h}.npz') as design:
    assert np.array_equal(u.row,design['eval_idx']) and np.array_equal(u.y,design['y']) and np.array_equal(u.person,design['subject'])
    assert np.array_equal(t[t.fold!=h].row,design['train_idx'])
    align+=len(u)
   for seed in (36101,36102):
    for arm in ('P3','P6','M3','M6','CE','LS10','S3a','S6a'):
     stem=f'{ds}_{h}_{seed}_{arm}'
     with npz(new,'gait/predictions/'+stem+'.npz') as data:
      z=data['z']; assert z.shape==(2,len(u),len(names)) and np.isfinite(z).all()
      src=old if arm in ('P3','P6','M3','M6') else new
      name=('investigation/results/runs/' if src is old else 'gait/new_models/')+stem+'.npz'
      with npz(src,name) as orig:
       err=float(abs(z[0]-orig['logits']).max()); flips=int(np.sum(z[0].argmax(-1)!=orig['logits'].argmax(-1)))
       assert flips==0 and err<1e-5
       replay.append(dict(ds=ds,h=h,seed=seed,arm=arm,maxerr=err,flips=flips))
      pred=z.argmax(-1)
      for pid,g in u.groupby('person'):
       ix=g.index.to_numpy()
       f1=100*f1_score(g.y,pred[0,ix],average='macro',labels=list(range(len(names))),zero_division=0)
       acc=100*np.mean(g.y.to_numpy()==pred[0,ix])
       r=refnat.loc[(ds,h,seed,arm,pid)]
       max_f=max(max_f,abs(f1-r.macro_f1),abs(acc-r.acc))
       native.append(dict(ds=ds,h=h,seed=seed,arm=arm,person=pid,f1=f1,acc=acc))
       for act,gg in g.groupby('act'):
        ix=gg.index.to_numpy()
        a,b=(100*np.mean(pred[k,ix]==dest) for k in (0,1))
        r=refdir.loc[(ds,h,seed,arm,pid,act)]
        max_d=max(max_d,abs(a-r.fwd),abs(b-r.back))
        dirrows.append(dict(ds=ds,h=h,seed=seed,arm=arm,person=pid,act=act,fwd=a,back=b,change=b-a))
        if arm=='P3':
         dct={'real':z[None,:,ix],'ft':data['ft'][:,:,ix],'it':data['it'][:,:,ix],'dense':data['dense'][None,:,ix],'five':np.stack([z[0,ix],data['rev5'][ix]])[None]}
         for cond,arr in dct.items():
          pr=arr.argmax(-1); a,b=(100*np.mean(pr[:,k]==dest) for k in (0,1))
          rr=refphase.loc[(ds,h,seed,arm,pid,act,cond)]
          max_phase=max(max_phase,abs(a-rr.fwd),abs(b-rr.back))
          phases.append(dict(ds=ds,person=pid,seed=seed,act=act,condition=cond,fwd=a,back=b,change=b-a))
 assert max(max_d,max_f,max_phase)<2e-5,(max_d,max_f,max_phase)
 # Recompute all stored natural vs reversed readout from actual scores (not prior CSV).
 extra=table(new,'extra_detail.csv'); extra['auc']=pd.to_numeric(extra.auc,errors='coerce')
 ref=extra.set_index(['ds','h','seed','person','task','pair','space'])
 scores=[]; max_auc=0.
 for ds in ('AICOS','MOT','WISDM','KU'):
  for h in (1,2,3):
   with npz(new,f'gait/separation_predictions/natural_{ds}_{h}.npz') as sp:
    for key in sp.files:
     if not key.endswith('_y'): continue
     prefix=key[:-2]; seed,a,b,task=prefix.split('_'); task=('natural','reverse')[int(task)]
     y,p=sp[key],sp[prefix+'_p']; pair=a+'-'+b
     for space in ('full','row','orthogonal'):
      sc=sp[prefix+'_'+space]
      for pid in np.unique(p):
       m=p==pid; auc=100*roc_auc_score(y[m],sc[m])
       rr=ref.loc[(ds,h,int(seed),pid,task,pair,space),'auc']
       max_auc=max(max_auc,abs(auc-rr))
       scores.append(dict(ds=ds,h=h,seed=int(seed),person=pid,task=task,pair=pair,space=space,auc=auc))
 assert max_auc<2e-5,max_auc
 # Stats independent RNG and paired participant resampling, dataset equal weight.
 rng=np.random.default_rng(32030)
 def ci(v):
  v=np.asarray(v,float)
  bs=rng.choice(v,(20000,len(v)),replace=True).mean(1)
  return v.mean(),*np.quantile(bs,[.025,.975]),len(v),sum(v>0)
 nr=pd.DataFrame(native).groupby(['ds','arm','person'])[['f1','acc']].mean().reset_index()
 nwide=nr.pivot(index=['ds','person'],columns='arm',values='f1')
 contrasts=[]
 pairs=[('P6','P3'),('M6','M3'),('S6a','S3a'),('S6a','P6'),('P6','CE'),('P3','CE'),('S6a','LS10'),('P6','LS10')]
 for d,g in nwide.groupby(level='ds'):
  for a,b in pairs:
   v=g[a]-g[b];m,lo,hi,n,pos=ci(v)
   contrasts.append(dict(ds=d,contrast=a+'-'+b,mean=m,lo=lo,hi=hi,n=n,positive=pos))
 for a,b in pairs:
  vals=[(g[a]-g[b]).to_numpy() for d,g in nwide.groupby(level='ds') if d!='KU']
  bs=np.mean([rng.choice(v,(20000,len(v)),replace=True).mean(1) for v in vals],axis=0)
  contrasts.append(dict(ds='main_equal_3',contrast=a+'-'+b,mean=np.mean([v.mean() for v in vals]),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),n=sum(map(len,vals)),positive=sum((v>0).sum() for v in vals)))
 sw=pd.DataFrame(scores).groupby(['ds','pair','task','space','person']).auc.mean().unstack(['task','space'])
 joint=[]
 for ds,g in sw.groupby(level='ds'):
  pair='walk-stairs' if ds=='WISDM' else 'walk-down'
  x=g.xs(pair,level='pair'); d=x[('reverse','full')]-x[('reverse','row')]; n=x[('natural','full')]-x[('natural','row')]
  m,lo,hi,nn,pos=ci(d-n)
  joint.append(dict(ds=ds,pair=pair,reverse_gap=d.mean(),natural_gap=n.mean(),delta=m,lo=lo,hi=hi,n=nn,positive=pos))
 # Write only after all checks; no original file overwritten.
 DST.mkdir(); (DST/'independent_audit').mkdir()
 for f,b in selected.items():
  target=DST/PurePosixPath(f);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)
  assert hashlib.sha256(target.read_bytes()).hexdigest()==hashlib.sha256(b).hexdigest()
 save(records,'zip_members_sha256.csv');save(source_rows,'source_population.csv');save(replay,'replay_archives.csv')
 save(nr,'native_person.csv');save(contrasts,'native_contrasts.csv')
 save(pd.DataFrame(phases).groupby(['ds','act','condition','person'])[['fwd','back','change']].mean().groupby(['ds','act','condition']).mean().reset_index(),'phase_recomputed.csv')
 save(joint,'joint_tasks_recomputed.csv')
 receipt=dict(zip_sha256=sha(SRC),prior_sha256=sha(PRIOR),zip_members=len(files),verified_member_hashes=len(expected),retained_files=len(selected),retained_bytes=sum(len(b) for b in selected.values()),aligned_windows=align,replayed_logit_archives=len(replay),max_logit_difference=max(x['maxerr'] for x in replay),logit_flips=sum(x['flips'] for x in replay),native_records=len(native),direction_records=len(dirrows),phase_records=len(phases),natural_reverse_auc_records=len(scores),max_f1_acc_error=max_f,max_direction_error=max_d,max_phase_error=max_phase,max_auc_error=max_auc)
 (DST/'independent_audit'/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
 print(json.dumps(receipt,indent=2));print(pd.DataFrame(contrasts).query("ds=='main_equal_3'").to_string(index=False));print(pd.DataFrame(joint).to_string(index=False))
