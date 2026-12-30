from pathlib import Path
import hashlib, zipfile, io, gzip, json
import numpy as np, pandas as pd
from scipy.special import logsumexp
import argparse
ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--zip',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
args=ap.parse_args(); BASE=args.root; ZIP=args.zip; OUT=args.out
assert hashlib.sha256(ZIP.read_bytes()).hexdigest()=='ef3d46ada02f69fb4db76f640684f7be624a8cb63c4cda2ce14551463a8604e9'
assert not OUT.exists(); OUT.mkdir()
A=['P3','P6','M3','M6','S3','S6','LS10']
C={'M6-P6':('M6','P6'),'M3-P3':('M3','P3'),'S6-M6':('S6','M6'),'S3-M3':('S3','M3'),'M6-LS10':('M6','LS10'),'M6-M3':('M6','M3')}
with zipfile.ZipFile(ZIP) as f:
 assert f.testzip() is None
 ledger=pd.read_csv(io.BytesIO(gzip.decompress(f.read('frozen_pairs/pair_ledger.csv.gz')))).reset_index(names='pairid')
 obs=pd.read_csv(io.BytesIO(gzip.decompress(f.read('results/pair_scores.csv.gz'))))
 assert len(ledger)==48463 and len(obs)==678482
 near=ledger.loc[ledger['mode'].eq('near')].copy()
 assert len(near)==11638
 obs=obs.loc[obs['mode'].eq('near')].set_index(['ds','seed','arm','pairid']).sort_index()
frames=[]; ts=[]; qa=[]; winners=[]; marginmax=0
for (ds,fold),q in near.groupby(['ds','fold'],sort=True):
 chapter='07_pms_supervision' if ds in ['MOT','KU'] else '17_pms_remaining_libraries'
 folder=BASE/'archives/HAR_20261230/dot'/chapter
 lane='T'+''.join(str(k) for k in [1,2,3] if k!=fold)+'_V'+str(fold)
 md=pd.read_csv(folder/'metadata'/f'{ds}_V{fold}_query.csv')
 assert md.native_eval_row.is_unique
 ix=pd.Index(md.native_eval_row).get_indexer(q.id_i); jx=pd.Index(md.native_eval_row).get_indexer(q.id_j)
 assert np.min(ix)>=0 and np.min(jx)>=0
 np.testing.assert_array_equal(md.person.to_numpy()[ix],q.person);np.testing.assert_array_equal(md.person.to_numpy()[jx],q.person)
 np.testing.assert_array_equal(md.y.to_numpy()[ix],q.y_i);np.testing.assert_array_equal(md.y.to_numpy()[jx],q.y_j)
 assert np.array_equal(q.a.to_numpy(),q.y_i.to_numpy()) and np.array_equal(q.b.to_numpy(),q.y_j.to_numpy())
 inds=np.r_[ix,jx]; y=np.r_[q.y_i,q.y_j].astype(int);r=np.r_[q.y_j,q.y_i].astype(int)
 N=len(y); ar=np.arange(N)
 keys=pd.concat([q[['pairid','ds','person','classpair','close']]]*2,ignore_index=True)
 keys['endpoint']=np.repeat([0,1],len(q)); keys['scope']=np.where(keys.close,'close','notclose')
 keys['y']=y;keys['rival']=r
 for seed in [24101,24102]:
  path=folder/'endpoints'/f'{ds}_{lane}_s{seed}'/'all_source_validation_logits.npz'
  cmp=json.loads((path.parent/'COMPLETE.json').read_text(encoding='utf-8'))
  assert cmp['logits_pack_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
  with np.load(path,allow_pickle=False) as h:
   for k in ['native_eval_row','y','person','paired_row']:np.testing.assert_array_equal(h[k],md[k])
   vals={}
   for a in A:
    z=h[a][inds].astype(np.float64);pred=z.argmax(1);z_y=z[ar,y];z_r=z[ar,r];m=z_y-z_r
    rr=obs.loc[(ds,seed,a)].reindex(q.pairid)
    np.testing.assert_array_equal(pred[:len(q)],rr.multiclass_pred_i);np.testing.assert_array_equal(pred[len(q):],rr.multiclass_pred_j)
    recorded=np.r_[rr.margin_i,-rr.margin_j]; err=float(np.max(np.abs(recorded-m)));marginmax=max(err,marginmax)
    assert err<1e-7
    win=(m>0)|((m==0)&(y<r));correct=pred==y
    assert np.all(win[correct])
    # C fully correct, R loses to specified rival, O beats rival but loses to another class.
    st=np.where(correct,0,np.where(win,2,1))
    local=np.logaddexp(0,-m);total=logsumexp(z,axis=1)-z_y;other=total-local
    assert other.min()>-1e-12
    qa.append(dict(ds=ds,fold=fold,seed=seed,arm=a,endpoints=N,ties=int((m==0).sum()),margin_err=err))
    v=keys.assign(seed=seed,arm=a,C=(st==0).astype(float),R=(st==1).astype(float),O=(st==2).astype(float),A2=win.astype(float),AK=correct.astype(float),NLL2=local,NLL_other=other,NLL=total)
    frames.append(v);vals[a]=(st,pred)
   for name,(a,b) in C.items():
    x,px=vals[b];t,pt=vals[a];k=keys.assign(seed=seed,contrast=name)
    for ii,ch in enumerate('CRO'):
     for jj,dh in enumerate('CRO'):k[ch+'_'+dh]=((x==ii)&(t==jj)).astype(float)
    ts.append(k)
    # Actual winner class among O endpoints. Net mass by true/competitor/winner.
    for arm,state,prediction,sign in [(a,t,pt,1),(b,x,px,-1)]:
     for winner in range(h[a].shape[1]):
      w=keys.assign(seed=seed,contrast=name,winner=winner,netO=sign*((state==2)&(prediction==winner)).astype(float))
      winners.append(w.groupby(['ds','person','classpair','scope','seed','contrast','y','rival','winner'],as_index=False).netO.mean())
V=pd.concat(frames,ignore_index=True);T=pd.concat(ts,ignore_index=True)
assert V.shape[0]==11638*14*2
metrics=['C','R','O','A2','AK','NLL2','NLL_other','NLL']
tr=[a+'_'+b for a in 'CRO' for b in 'CRO']
keys=['ds','person','classpair','scope','seed']
# equal endpoints, windows within classpair; then equally average seeds and classpairs before persons
group=V.groupby(keys+['arm'])[metrics].mean().reset_index()
g=group.pivot(index=keys,columns='arm',values=metrics)
deltas=[]
for name,(a,b) in C.items():
 d=g.xs(a,axis=1,level='arm')-g.xs(b,axis=1,level='arm')
 deltas.append(d.reset_index().assign(contrast=name))
D=pd.concat(deltas,ignore_index=True)
G=T.groupby(keys+['contrast'])[tr].mean().reset_index()
D=D.merge(G,on=keys+['contrast'],validate='one_to_one')
for name,(u,v) in {'axis_mass_interaction':('M6-P6','M3-P3'),'axis_allocation_interaction':('S6-M6','S3-M3')}.items():
 a=D[D.contrast==u].set_index(keys)[metrics+tr];b=D[D.contrast==v].set_index(keys)[metrics+tr]
 assert a.index.equals(b.index)
 D=pd.concat([D,(a-b).reset_index().assign(contrast=name)],ignore_index=True)
for name in ['A2','AK','O','C','R']: assert D[name].notna().all()
assert np.max(np.abs(D.A2-D.AK-D.O))<1e-12
assert np.max(np.abs(D.NLL-D.NLL2-D.NLL_other))<1e-12
assert np.max(np.abs(D.O-(D.C_O+D.R_O-D.O_C-D.O_R)))<1e-12
D[['C','R','O','A2','AK']+tr]*=100
P=D.groupby(['ds','person','scope','contrast'])[metrics+tr].mean().reset_index()
# Within-person difference close minus notclose, only common classpair and seed supports.
idx=['ds','person','classpair','seed','contrast']
a=D[D.scope=='close'].set_index(idx)[metrics+tr];b=D[D.scope=='notclose'].set_index(idx)[metrics+tr];i=a.index.intersection(b.index)
E=(a.loc[i]-b.loc[i]).reset_index().assign(scope='close_minus_notclose_common')
E=E.groupby(['ds','person','scope','contrast'])[metrics+tr].mean().reset_index()
P=pd.concat([P,E],ignore_index=True);P.to_csv(OUT/'person_state.csv',index=False)
rows=[]; boot=10000
for (scope,contrast),l in P.groupby(['scope','contrast']):
 libs=[];means=[]
 for num,(ds,k) in enumerate(l.groupby('ds')):
  m=k[metrics+tr].to_numpy(); rng=np.random.default_rng(np.random.SeedSequence([20261230,num]))
  B=m[rng.integers(len(m),size=(boot,len(m)))].mean(1);mean=m.mean(0)
  if ds!='KU':libs.append(B);means.append(mean)
  for j,key in enumerate(metrics+tr):rows.append([scope,contrast,ds,key,len(m),mean[j],*np.quantile(B[:,j],[.025,.975])])
 B=np.mean(libs,axis=0);mean=np.mean(means,axis=0)
 for j,key in enumerate(metrics+tr):rows.append([scope,contrast,'main_equal',key,int((l.ds!='KU').sum()),mean[j],*np.quantile(B[:,j],[.025,.975])])
R=pd.DataFrame(rows,columns=['scope','contrast','ds','metric','people','mean','lo','hi']);R.to_csv(OUT/'intervals.csv',index=False)
seed=D.groupby(['scope','contrast','ds','seed','person'])[metrics+tr].mean().groupby(['scope','contrast','ds','seed']).mean().reset_index()
seed.to_csv(OUT/'seeds.csv',index=False)
D.groupby(['ds','scope','classpair','contrast','person'])[metrics+tr].mean().groupby(['ds','scope','classpair','contrast']).mean().reset_index().to_csv(OUT/'classpair.csv',index=False)
# Class-specific winner contributions conditional each endpoint orientation; retain per-person + y/rival groups, descriptive.
W=pd.concat(winners,ignore_index=True)
W.groupby(['ds','classpair','scope','contrast','y','rival','winner','person']).netO.sum().groupby(['ds','classpair','scope','contrast','y','rival','winner']).mean().div(2).mul(100).rename('net_O_pp').reset_index().to_csv(OUT/'other_winner.csv',index=False)
pd.DataFrame(qa).to_csv(OUT/'qa.csv',index=False)
print('QA',len(V),len(T),'ties',sum(k['ties'] for k in qa),'max margin diff',marginmax)
print(R.query("scope=='close' and ds=='main_equal' and metric in ['A2','AK','O','NLL2','NLL_other','NLL','C_O','R_O','O_C','O_R']").to_string(index=False))
print('COMMON',R.query("scope=='close_minus_notclose_common' and ds=='main_equal' and contrast in ['axis_mass_interaction','axis_allocation_interaction'] and metric in ['A2','AK','O','NLL2','NLL_other']").to_string(index=False))

# Sensitivity of delta-O: exclude each library or one person, preserve equal-library weighting.
sens=[]
for scope in ['close','close_minus_notclose_common']:
 q=P.query("scope==@scope and contrast=='axis_mass_interaction' and ds!='KU'")
 for d in q.ds.unique():
  g=q[q.ds!=d]; b=[]
  for i,(ds,lib) in enumerate(g.groupby('ds')):
   x=lib.O.to_numpy(); rng=np.random.default_rng(634100+i); b.append(x[rng.integers(0,len(x),(10000,len(x)))].mean(1))
  sens.append(dict(scope=scope,exclude=d,kind='library',mean=g.groupby('ds').O.mean().mean(),lo=np.quantile(np.mean(b,axis=0),.025),hi=np.quantile(np.mean(b,axis=0),.975)))
 for d,g in q.groupby('ds'):
  h=q[q.ds!=d].groupby('ds').O.mean().sum()
  for person in g.person:
   sens.append(dict(scope=scope,exclude=f'{d}:{person}',kind='person',mean=(h+g[g.person!=person].O.mean())/3,lo=np.nan,hi=np.nan))
pd.DataFrame(sens).to_csv(OUT/'sensitivity.csv',index=False)


# Illustrative wider joint endpoint intervals; NOT a predeclared multiplicity correction.
wide=[]
for scope in ['close','close_minus_notclose_common']:
 q=P.query("scope==@scope and contrast=='axis_mass_interaction' and ds!='KU'")
 B=[]
 for n,(ds,g) in enumerate(q.groupby('ds')):
  a=g[['O','A2','AK','NLL2','NLL_other']].to_numpy();rng=np.random.default_rng(7791+n)
  B.append(a[rng.integers(0,len(a),(50000,len(a)))].mean(1))
 b=np.mean(B,axis=0)
 for level in [.95,1-.05/3,.99]:
  lo,hi=np.quantile(b[:,0],[(1-level)/2,1-(1-level)/2])
  wide.append(dict(scope=scope,level=level,low=lo,high=hi))
pd.DataFrame(wide).to_csv(OUT/'interval_sensitivity.csv',index=False)
