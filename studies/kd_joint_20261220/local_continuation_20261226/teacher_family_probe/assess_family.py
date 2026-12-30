"""Teacher-family signal diagnostic from paired replay files; bootstrap on persons and seeds."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from itertools import product
import json,hashlib
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;OUT=HERE/'outputs'
SEEDS=(9101,9102,9103,9201,9202,9203)
N={'UCI':(17,5902,3),'MOT':(24,10709,4)}
PAIR={
 'TREE_to_TREE':('tree_delta','tree_proj'), 'CNN_to_CNN':('cnn_delta','cnn_proj'),
 'TREE_to_CNN':('cnn_delta','tree_proj'), 'CNN_to_TREE':('tree_delta','cnn_proj'),
 'TREE_to_CNN_energy':('cnn_delta','tree_proj_matched'), 'CNN_to_TREE_energy':('tree_delta','cnn_proj_matched'),
 'TREE_signal_to_CNN':('cnn_delta','tree_delta'), 'TREE_signal_to_CNN_energy':('cnn_delta','tree_raw_matched'),
 'OAID_to_OAID':('oaid_teacher','oaid_proj'), 'OAID_to_TREE':('tree_delta','oaid_proj'), 'OAID_to_CNN':('cnn_delta','oaid_proj'),
 'mimic3_to_CNN':('cnn_delta','mimic_s3'), 'mimicdiff_to_CNN':('cnn_delta','mimic_sd'), 'mimic6_to_CNN':('cnn_delta','mimic_s6')}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(d,name):
 p=OUT/name;assert not p.exists();d.to_csv(p,index=False,float_format='%.10g')
def read(path):
 with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def center(x,g):
 vals=np.unique(g);ii=np.searchsorted(vals,g)
 means=np.stack([x[:,g==v].mean(1) for v in vals],axis=1)
 return x-means[:,ii],means[:,ii]
def matrix(a,b,w):
 # a,b [seed,window,class]; return [seed,seed,3] for E T^T T, P^T P, T^T P.
 return np.stack([np.einsum('sic,tic,i->st',u,v,w,optimize=True) for u,v in [(a,a),(b,b),(a,b)]],axis=2)
def signal_components(a,b,y,split,weighting,tr=None):
 allc=np.arange(len(y)); dyn=y<split; stat=~dyn
 ac,ag=center(a,y);bc,bg=center(b,y)
 def com(x,z,keep):
  q=y[keep];w=np.ones(len(q))
  if weighting=='class':w=1/np.bincount(q,minlength=6)[q]
  w=w/w.sum()
  return matrix(x[:,keep],z[:,keep],w)
 o={k:com(x,z,mask) for k,x,z,mask in [
  ('all',a,b,np.ones(len(y),bool)),('group',ag,bg,np.ones(len(y),bool)),('within',ac,bc,np.ones(len(y),bool)),
  ('dynamic',a,b,dyn),('dynamic_within',ac,bc,dyn),('static',a,b,stat),('static_within',ac,bc,stat)]}
 np.testing.assert_allclose(o['all'],o['group']+o['within'],atol=1e-12)
 if tr is not None:
  _,ix=np.unique(np.c_[y,tr],axis=0,return_inverse=True);av,gm=center(a,ix);bv,gn=center(b,ix)
  o['trial_within']=com(av,bv,np.ones(len(y),bool));o['between_trials']=com(gm-ag,gn-bg,np.ones(len(y),bool))
  np.testing.assert_allclose(o['within'],o['trial_within']+o['between_trials'],atol=1e-12)
 return o
def moments(G,style):
 if style=='diag':return np.diagonal(G,axis1=-3,axis2=-2).mean(-1)
 if style=='seedmean':return G.mean(axis=(-3,-2))
 if style=='cross':
  mask=~np.eye(6,dtype=bool);return G[...,mask,:].mean(-2)
 raise ValueError(style)
def values(z):
 t,p,u=np.moveaxis(z,-1,0)
 def div(x,y):return np.divide(x,y,out=np.full_like(np.asarray(x,dtype=float),np.nan),where=y>1e-12)
 gain=div(2*u-p,t)
 co=div(u,np.sqrt(np.maximum(t*p,0)))
 return np.stack((gain,co,np.maximum(co,0)**2,t,p,2*u-p),axis=-1)
def ci(x):
 valid=x[np.isfinite(x)]
 if len(valid)<.99*len(x):return float('nan'),float('nan')
 return np.quantile(valid,[.025,.975])
def draw(n):
 r=np.random.default_rng(12262026);people=r.integers(n,size=(10000,n));seed=r.integers(6,size=(10000,6))
 pw=np.stack([(people==j).sum(1) for j in range(n)],axis=1)/n
 sw=np.stack([(seed==j).sum(1) for j in range(6)],axis=1)
 wb={}
 wb['diag']=np.einsum('bi,ij->bij',sw,np.eye(6))/6
 x=sw[:,:,None]*sw[:,None,:]
 wb['seedmean']=x/36;off=x*(~np.eye(6,dtype=bool))[None];den=off.sum((1,2))
 wb['cross']=np.divide(off,den[:,None,None],out=np.full_like(off,np.nan,dtype=float),where=den[:,None,None]>0)
 return people,pw,wb
def bootstrap(G,style,draws,combined=True):
 ix,pw,wb=draws
 person=moments(G,style);point=values(person.mean(0));pboot=values(person[ix].mean(1));cboot=None
 if combined:
  Q=(pw@G.reshape(len(G),-1)).reshape(-1,6,6,3);cboot=values(np.einsum('bijc,bij->bc',Q,wb[style],optimize=True))
 return point,pboot,cboot
def person_scores(ds,h,data,collection,decision):
 main=data[0];ids=main['person'];y0=main['y'];split=N[ds][2]
 for si,z in enumerate(data):
  for k in ('row','person','y'):np.testing.assert_array_equal(main[k],z[k])
 for who in np.unique(ids):
  use=ids==who;y=y0[use];assert set(y)==set(range(6));trial=main['trial'][use] if ds=='MOT' else None
  if trial is not None:
   mm=pd.DataFrame(dict(y=y,trial=trial,start=main['start'][use]))
   assert mm.groupby(['y','trial']).start.apply(lambda x:x.sort_values().diff().min()).min()>=100
  stack={field:np.stack([z[field][use] for z in data]) for field in set(q for p in PAIR.values() for q in p)}
  for name,(target,pred) in PAIR.items():
   a,b=stack[target],stack[pred]
   for weight in ('class','window'):
    C=signal_components(a,b,y,split,weight,trial)
    for comp,G in C.items():
     collection.setdefault((ds,name,weight,comp),[]).append((int(who),h,G))
  # Rescue margin on residual LS error windows; fully retrospective diagnostic.
  for seed,z,a in zip(SEEDS,data,stack['cnn_delta']):
   ls=z['ls'][use];rescue=(z['cnn3'][use]!=y)&(z['cnn6'][use]==y);wrong=ls!=y;need=rescue&wrong;unrelated=wrong&~rescue
   at=a[np.arange(len(y)),y]-a[np.arange(len(y)),ls]
   ac=center(a[None],y)[0][0];act=ac[np.arange(len(y)),y]-ac[np.arange(len(y)),ls]
   for arm,field in [('CNN_proj','cnn_proj'),('TREE_proj_energy','tree_proj_matched'),('OAID_proj','oaid_proj'),('mimic3','mimic_s3'),('mimic6','mimic_s6')]:
    b=z[field][use];bt=b[np.arange(len(y)),y]-b[np.arange(len(y)),ls]
    bc=center(b[None],y)[0][0];bct=bc[np.arange(len(y)),y]-bc[np.arange(len(y)),ls]
    rec=dict(ds=ds,h=h,person=int(who),seed=seed,arm=arm,rescue=rescue.mean(),already=(rescue&~wrong).mean(),need=need.mean(),wrong=wrong.mean())
    for g,mask in [('needed',need),('other_wrong',unrelated)]:
     rec[g+'_mass']=mask.mean()
     rec[g+'_target_up']=(mask&(at>0)).mean()
     rec[g+'_pred_up']=(mask&(bt>0)).mean()
     rec[g+'_sign_match']=(mask&((bt>0)==(at>0))).mean()
     rec[g+'_center_target_up']=(mask&(act>0)).mean()
     rec[g+'_center_pred_up']=(mask&(bct>0)).mean()
     rec[g+'_center_sign_match']=(mask&((bct>0)==(act>0))).mean()
     for key,w in [('tt',act*act),('pp',bct*bct),('tp',act*bct),('center_pred_margin',bct),('center_target_margin',act),('pred_margin',bt),('target_margin',at)]:
      rec[g+'_'+key]=(w*mask).mean()
    decision.append(rec)
def read_all():
 collection={};dec=[];checked=[]
 man=pd.read_csv(OUT/'input_manifest.csv').set_index(['ds','h','seed'])
 for ds,(n,nrows,split) in N.items():
  rows=[];people=[]
  for h in range(4):
   dat=[]
   for seed in SEEDS:
    path=OUT/f'{ds}_h{h}_s{seed}_signals.npz'
    assert sha(path)==man.loc[(ds,h,seed),'signal_sha256']
    z=read(path);dat.append(z);checked.append(path)
   rows.extend(dat[0]['row']);people.extend(np.unique(dat[0]['person']))
   person_scores(ds,h,dat,collection,dec)
  assert len(set(rows))==len(rows)==nrows and len(set(people))==len(people)==n
 return collection,pd.DataFrame(dec),len(checked)
def report(collection):
 records=[];pers=[];comb_cache={};allG={}
 draws={ds:draw(n) for ds,(n,_,_) in N.items()}
 for key,entries in collection.items():
  ds,pair,weight,comp=key;n=N[ds][0];entries=sorted(entries,key=lambda x:x[0])
  ids=np.array([e[0] for e in entries]);fold=np.array([e[1] for e in entries]);G=np.stack([e[2] for e in entries]);assert G.shape==(n,6,6,3)
  allG[key]=(ids,fold,G)
  for style in ('diag','cross','seedmean'):
   d=draws[ds];combined=(weight=='class' and comp in ('all','within','trial_within'))
   point,pb,cb=bootstrap(G,style,d,combined)
   person=values(moments(G,style))
   folds=[values(moments(G[fold==f],style).mean(0))[0] for f in range(4)]
   seeds=[values(G[:,s,s,:].mean(0))[0] for s in range(6)]
   for p,ff,v in zip(ids,fold,person):
    pers.append(dict(ds=ds,pair=pair,weight=weight,component=comp,style=style,person=p,fold=ff,gain=v[0],cosine=v[1],best_scale_gain=v[2],teacher_energy=v[3],prediction_energy=v[4],reduction=v[5]))
   if paired_key(pair,weight,comp,style):comb_cache[(key,style)]=(point,pb,cb)
   for j,metric in enumerate(('gain','cosine','best_scale_gain','teacher_energy','prediction_energy','reduction')):
    plo,phi=ci(pb[:,j]);clo,chi=ci(cb[:,j]) if cb is not None else (np.nan,np.nan)
    records.append(dict(ds=ds,pair=pair,weight=weight,component=comp,style=style,metric=metric,mean=point[j],
                        person_lo=plo,person_hi=phi,person_seed_lo=clo,person_seed_hi=chi,people_pos=int(np.sum(person[:,0]>0)),folds_pos=int(np.sum(np.array(folds)>0)),same_seeds_pos=int(np.sum(np.array(seeds)>0))))
 out=pd.DataFrame(records);save(out,'family_summary.csv');save(pd.DataFrame(pers),'family_people.csv.gz')
 # Direct paired differences against same held CNN target; not "significance of one but not another".
 differences=[]
 for ds in N:
  for comp in ('all','within','trial_within'):
   for style in ('diag','cross','seedmean'):
    key=((ds,'CNN_to_CNN','class',comp),style)
    if key not in comb_cache:continue
    a=comb_cache[key]
    for ref in ('TREE_to_CNN_energy','OAID_to_CNN','mimic3_to_CNN','mimic6_to_CNN'):
     k=((ds,ref,'class',comp),style);b=comb_cache[k]
     delta=a[0][0]-b[0][0]
     plo,phi=ci(a[1][:,0]-b[1][:,0]);clo,chi=ci(a[2][:,0]-b[2][:,0])
     differences.append(dict(ds=ds,component=comp,style=style,comparison='CNN_to_CNN_minus_'+ref,gain_diff=delta,person_lo=plo,person_hi=phi,person_seed_lo=clo,person_seed_hi=chi))
 save(pd.DataFrame(differences),'family_differences.csv')
 print(out.query("weight=='class' and metric=='gain' and style=='cross' and component in ['all','within','trial_within'] and pair in ['TREE_to_TREE','CNN_to_CNN','TREE_to_CNN_energy','OAID_to_CNN','mimic3_to_CNN','mimic6_to_CNN']").round(4).to_string(index=False),flush=True)
def paired_key(pair,w,c,s):return w=='class' and c in ('all','within','trial_within') and pair in ('CNN_to_CNN','TREE_to_CNN_energy','OAID_to_CNN','mimic3_to_CNN','mimic6_to_CNN')
def decision_summary(dec):
 save(dec,'rescue_people_seed.csv.gz');z=[]
 for (ds,arm),g in dec.groupby(['ds','arm']):
  d=g.groupby('person').mean(numeric_only=True);x=d.values;n=len(x);idx=np.random.default_rng(12262026).integers(n,size=(10000,n))
  order={k:i for i,k in enumerate(d.columns)}
  def calc(v,name):
   def g(k):return v[...,order[k]]
   if name=='rescue_share':return 100*g('rescue')
   if name=='already_ls_correct':return 100*g('already')/g('rescue')
   if name=='needed_share':return 100*g('need')
   part,metric=name.split(':')
   q=g(part+'_mass')
   if metric=='center_cosine':
    return g(part+'_tp')/np.sqrt(g(part+'_tt')*g(part+'_pp'))
   if metric=='center_gain':
    return 1-(g(part+'_tt')+g(part+'_pp')-2*g(part+'_tp'))/g(part+'_tt')
   return g(part+'_'+metric)/q
  metrics=['rescue_share','already_ls_correct','needed_share']+[part+':'+metric for part in ('needed','other_wrong') for metric in ('target_up','pred_up','sign_match','center_target_up','center_pred_up','center_sign_match','center_cosine','center_gain','pred_margin','target_margin','center_pred_margin','center_target_margin')]
  boot=x[idx].mean(1)
  for k in metrics:
   point=calc(x.mean(0),k);l,h=ci(calc(boot,k));z.append(dict(ds=ds,arm=arm,metric=k,mean=point,lo=l,hi=h))
 save(pd.DataFrame(z),'rescue_summary.csv')
 print(pd.DataFrame(z).query("arm=='CNN_proj' and metric in ['rescue_share','already_ls_correct','needed_share','needed:target_up','needed:pred_up','needed:center_sign_match','needed:center_cosine','needed:center_gain']").round(4).to_string(index=False))
def synthetic():
 rng=np.random.default_rng(1);a=rng.normal(size=(1,12,6))+0.1*rng.normal(size=(6,12,6));b=rng.normal(size=(6,12,6));w=np.ones(12)/12
 G=matrix(a,b,w);explicit=np.array([np.sum(a[i]*b[j]*w[:,None]) for i,j in product(range(6),repeat=2) if i!=j])
 np.testing.assert_allclose(moments(G,'cross')[2],explicit.mean(),atol=1e-12)
 for v,expected in [(a,1.),(0*a,0.),(-a,-3.)]:
  g=matrix(a,v,w)
  for style in ('diag','cross','seedmean'):np.testing.assert_allclose(values(moments(g,style))[0],expected,atol=1e-10)
 print('Moment and exact 30-pair identities PASS',flush=True)
if __name__=='__main__':
 synthetic();c,d,n=read_all();assert n==48
 report(c);decision_summary(d);print('Completed 48 fold/seed projections, 41 people')
