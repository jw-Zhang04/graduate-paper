"""Cross-library common600 reproducible summary, reads complete *derived* scores only.
No data set raw rows, no partial runs, and does not pool unmatched populations.
"""
import hashlib,json
from pathlib import Path
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
COLUMNS=[f'F1_{i}' for i in range(6)]
REPS=['shape','raw','rms']; ARMS=['CE','LS10','KD3','KD6']
B=15000
paths={
 'KU':('KU-base-600_1200','outer.csv','outer_complete.json','outer_sha256',18,6,4),
 'MOT-total':('MOT-total-base-600_1200-v3','outer.csv','outer_complete.json','outer_sha256',24,6,4),
 'MOT-body':('MOT-body-base-600_1200-v3','outer.csv','outer_complete.json','outer_sha256',24,6,4),
 'UCI-total':('UCI-17-fixed600-v1','all_scores.csv','complete.json','all_scores_sha256',17,2,3),
 'UCI-body':('UCI-17-fixed600-v1','all_scores.csv','complete.json','all_scores_sha256',17,2,3),
}
data={}; manifest={}
for name,(folder,file,final,key,n,ns,kdyn) in paths.items():
 p=ROOT/'bridge_runs'/folder
 f=p/file; complete=json.loads((p/final).read_text()); digest=hashlib.sha256(f.read_bytes()).hexdigest()
 assert digest==complete[key],name
 d=pd.read_csv(f)
 if 'view' in d: d=d[d.view==name.split('-')[-1]].copy()
 else: d=d[d['mode']=='common600'].copy()
 assert len(d)==n*ns*3*4 and len(d.person.unique())==n and len(d.seed.unique())==ns
 assert set(d.steps)=={600} and set(d.rep)==set(REPS) and set(d.arm)==set(ARMS)
 assert not d.duplicated(['person','seed','rep','arm']).any()
 np.testing.assert_allclose(d.F1,d[COLUMNS].mean(axis=1),atol=1e-9)
 d['dyn']=d[COLUMNS[:kdyn]].mean(axis=1); d['stat']=d[COLUMNS[kdyn:]].mean(axis=1)
 d['D']=d.dyn-d.stat
 cmcols=[f'cm_{i}{j}' for i in range(6) for j in range(6)]
 if set(cmcols)<=set(d):
  cm=d[cmcols].to_numpy().reshape(-1,6,6)
  assert np.all(cm>=0) and np.all(cm==np.round(cm))
  np.testing.assert_array_equal(cm.sum(axis=(1,2)),d.windows)
  ntrue=cm.sum(2); npred=cm.sum(1); assert (ntrue>0).all()
  f1=200*np.diagonal(cm,axis1=1,axis2=2)/(ntrue+npred)
  np.testing.assert_allclose(f1,d[COLUMNS],atol=1e-9)
  d['U']=(200*np.minimum(ntrue,npred)/(ntrue+npred)).mean(axis=1)
  d['R']=d.U-d.F1
  assert (d.R>-1e-9).all()
 data[name]=d
 manifest[name]={'folder':folder,'file':file,'sha256':digest,'people':n,'seeds':ns,'dynamic_classes':kdyn}
rows=[]; within={}; metrics=['F1','dyn','stat','D','NLL','U','R']
def summarize(x,name,seedset,contrast,metric):
 x=x.groupby('person').mean() if x.index.nlevels>1 else x
 x=x.sort_index()
 a=x.to_numpy(); n=len(a)
 rng=np.random.default_rng(27101); samples=rng.integers(0,n,size=(B,n))
 lo,hi=np.quantile(a[samples].mean(1),[.025,.975])
 rows.append(dict(view=name,seedset=seedset,contrast=contrast,metric=metric,mean=float(a.mean()),lo=float(lo),hi=float(hi),n=n,positive=int((a>0).sum()),negative=int((a<0).sum())))
for seedset in ['all_frozen','matched_9101_9102']:
 for name,d in data.items():
  if seedset=='matched_9101_9102': d=d[d.seed.isin([9101,9102])]
  idx=['person','seed']
  for metric in metrics:
   if metric not in d: continue
   p=d.pivot(index=idx,columns=['rep','arm'],values=metric)
   for r in REPS:
    for arm in ARMS: summarize(p[r,arm],name,seedset,f'{r}:{arm}',metric)
    for desc,x in [(f'P:{r}:KD6-LS',p[r,'KD6']-p[r,'LS10']),(f'K:{r}:KD6-KD3',p[r,'KD6']-p[r,'KD3'])]:
     summarize(x,name,seedset,desc,metric);within[name,seedset,desc,metric]=x
    if r!='shape':
     a=p[r,'LS10']-p['shape','LS10']
     i=p[r,'KD6']-p[r,'KD3']-p['shape','KD6']+p['shape','KD3']
     for desc,x in [(f'A:{r}-shape:LS',a),(f'I:{r}-shape:KD6-KD3',i)]:
      summarize(x,name,seedset,desc,metric);within[name,seedset,desc,metric]=x
 for family in ['MOT','UCI']:
  for r in ['raw','rms']:
   for desc in [f'A:{r}-shape:LS',f'I:{r}-shape:KD6-KD3',f'P:{r}:KD6-LS']:
    for metric in metrics:
     b=within.get((family+'-body',seedset,desc,metric));t=within.get((family+'-total',seedset,desc,metric))
     if b is None: continue
     assert b.index.equals(t.index)
     summarize(b-t,family+' body-total',seedset,desc,metric)
results=pd.DataFrame(rows)
results.to_csv(OUT/'cross_library_summary.csv',index=False,float_format='%.9f')
(OUT/'input_manifest.json').write_text(json.dumps(manifest,indent=2))
# Verify all U/R equalities from aggregated entries where available.
for _,g in results.groupby(['view','seedset','contrast']):
 a=g.set_index('metric')['mean']
 if {'F1','U','R'}<=set(a.index): assert abs(a.F1-(a.U-a.R))<1e-8
# Main figure: all observed seeds. Dynamic/static are macro class means of full predictions.
rr=results[results.seedset=='all_frozen']
names=list(paths)
def cells(view,contrast,metric):
 r=rr[(rr.view==view)&(rr.contrast==contrast)&(rr.metric==metric)]
 assert len(r)==1
 return r.iloc[0][['mean','lo','hi']].to_numpy(float)
fig,ax=plt.subplots(1,3,figsize=(14,5.8),sharey=True,layout='constrained')
fig.suptitle('Common-600 original CNN: representation effects and six-axis KD vs label smoothing',fontsize=15,fontweight='bold')
ys=np.arange(len(names))
labels=[f'{n} ({manifest[n]["people"]}p, {manifest[n]["seeds"]} seeds)' for n in names]
styles=[('A:raw-shape:LS','raw','#bd5124'),('A:rms-shape:LS','shape + RMS','#2878a3')]
for c,label,color in styles:
 values=np.array([cells(n,c,'F1') for n in names]); y=ys+(-.13 if 'raw' in c else .13)
 ax[0].errorbar(values[:,0],y,xerr=[values[:,0]-values[:,1],values[:,2]-values[:,0]],fmt='o',capsize=3,color=color,label=label)
for m,label,color,dy in [('dyn','dynamic classes','#148866',-.13),('stat','static classes','#b84562',.13)]:
 values=np.array([cells(n,'A:raw-shape:LS',m) for n in names])
 ax[1].errorbar(values[:,0],ys+dy,xerr=[values[:,0]-values[:,1],values[:,2]-values[:,0]],fmt='o',capsize=3,color=color,label=label)
for rep,label,color,dy in [('shape','shape','#666666',-.20),('raw','raw','#bd5124',0),('rms','shape + RMS','#2878a3',.20)]:
 values=np.array([cells(n,f'P:{rep}:KD6-LS','F1') for n in names])
 ax[2].errorbar(values[:,0],ys+dy,xerr=[values[:,0]-values[:,1],values[:,2]-values[:,0]],fmt='o',capsize=3,color=color,label=label)
titles=['LS: macro F1 gain vs shape','LS raw: class-group F1 gain','KD6 minus same-input LS10']
for a,title in zip(ax,titles):
 a.set_title(title,fontsize=12)
 a.axvline(0,color='black',ls='--',lw=.8,alpha=.8)
 a.set_xlabel('Macro F1 change (percentage points)')
 a.grid(axis='x',alpha=.18)
 a.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=1,fontsize=9,frameon=False)
ax[0].set_yticks(ys,labels); ax[0].invert_yaxis()
fig.savefig(OUT/'cross_library_common600.png',dpi=180,bbox_inches='tight')
fig.savefig(OUT/'cross_library_common600.svg',bbox_inches='tight')
print('Verified',len(results),'aggregate rows; five views, 3 libraries; no pooling of independently sampled populations.')
for seedset in ['all_frozen','matched_9101_9102']:
 q=results.query("seedset==@seedset and contrast in ['A:raw-shape:LS','A:rms-shape:LS','P:rms:KD6-LS'] and metric in ['F1','dyn','stat','D']")
 print(seedset,q[['view','contrast','metric','mean','lo','hi','positive']].round(3).to_string(index=False))
