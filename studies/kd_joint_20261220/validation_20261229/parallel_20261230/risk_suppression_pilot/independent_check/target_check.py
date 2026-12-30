"""Direct independent reconstruction of frozen source-only target matrices. No new evaluation predictions."""
from pathlib import Path
import json,hashlib,numpy as np,pandas as pd
H=Path(__file__).resolve().parent; P=H.parent; PREV=P.parent/'algorithm_pilot'/'runs'
ARMS=('LS10','P3','P6','Suppress3','Suppress6','Shuffle3','Shuffle6','StudentOnlyNeg')
INT=ARMS[3:]
def sha(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
records=[];hashes=[];summary=[]
manifest=pd.read_csv(P/'RECIPE_SHA256.csv').set_index('file')
for p in sorted((P/'recipes').glob('*.npz')):
 ds,h,seed=p.stem.split('_');h=int(h);seed=int(seed)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest.loc[p.name,'sha256']
 o=PREV/f'{ds}_{h}_oof.npz'
 with np.load(o,allow_pickle=False) as v:rawy=v['teacher3'].argmin(1);q3=v['teacher3'];q6=v['teacher6'];z=v['student'];oldrow=v['train_row'];fold=v['group']
 assert np.all((q3==0).sum(1)==1) and np.all((q6==0).sum(1)==1)
 np.testing.assert_array_equal(q6.argmin(1),rawy);assert set(fold)=={1,2,3}-{h}
 with np.load(p,allow_pickle=False) as d:
  np.testing.assert_array_equal(oldrow,d['train_row'])
  i,g,w,r,g3,ra,rb,t=(d[x] for x in ('ii','gid','w','rival','groups','R3','R6','template'))
  info=json.loads(str(d['info']))
  assert len(i)==21600 and abs(w.sum()-450)<1e-9
  n=len(rawy);k=q3.shape[1];B=.1*(1-1/k);y=rawy[i];idx=np.arange(len(i))
  # All original training windows appear in the actual presentation stream.
  assert len(np.unique(i))==n
  g0=np.empty(n,dtype=int);g0[i]=g;np.testing.assert_array_equal(g0[i],g)
  ww=1/np.bincount(g0)[g0]
  for a,mat in ((q3,ra),(q6,rb)):
   raw=np.eye(k)[rawy].T@(ww[:,None]*a);raw/=raw.sum(1,keepdims=True)
   np.testing.assert_allclose(raw,mat,rtol=0,atol=1e-14)
  zz=z.copy();zz[np.arange(n),rawy]=-np.inf;np.testing.assert_array_equal(zz.argmax(1)[i],r)
  correct=z.argmax(1)[i]==y
  eye=np.eye(k)[y];base=(1-B)*eye+B*ra[y]
  Q={'LS10':.9*eye+.1/k,'P3':base,'P6':(1-B)*eye+B*rb[y]}
  for a in INT:
   per=d['perm_'+a];np.testing.assert_array_equal(np.sort(per),idx)
   np.testing.assert_array_equal(g3[per],g3)
   np.testing.assert_array_equal(w[per],w)
   np.testing.assert_array_equal(r[per],r)
   np.testing.assert_array_equal(y[per],y)
   Q[a]=base+t[per]
  local=[]
  for a,q in Q.items():
   assert sha(q)==info['qa'][a]['target_sha256']
   delta=q-base; dv=delta[idx,r]
   cls=np.stack([np.sum(delta[y==j]*w[y==j,None],axis=0) for j in range(k)])
   # Actual float32 target fed into model, relative to rounded P3.
   delta32=q.astype(np.float32).astype(float)-base.astype(np.float32).astype(float)
   cls32=np.stack([np.sum(delta32[y==j]*w[y==j,None],axis=0)/w[y==j].sum() for j in range(k)])
   row=dict(ds=ds,h=h,seed=seed,arm=a,rowmin=q.min(),rowsum_maxerr=np.max(abs(q.sum(1)-1)),true_class_masserr=np.max(abs(q[idx,y]-(1-B))),class_column_maxerr=np.max(abs(cls)),float32_classcol_maxerr=np.max(abs(cls32)),max_danger_increase=dv.max(),float32_max_danger_increase=delta32[idx,r].max(),half_cap_excess=np.max(-dv-.5*base[idx,r]),suppression=np.average(-dv,weights=w),tv=np.average(abs(delta).sum(1)/2,weights=w),rms=np.sqrt(np.average((delta**2).sum(1),weights=w)),exposure=np.average(dv<-1e-12,weights=w))
   for flag,mask in (('oof_correct',correct),('oof_wrong',~correct)):
    row[flag+'_weight']=w[mask].sum()/w.sum()
    row[flag+'_suppression']=np.average(-dv[mask],weights=w[mask]) if mask.any() else np.nan
    row[flag+'_exposure']=np.average(dv[mask]<-1e-12,weights=w[mask]) if mask.any() else np.nan
   if a in INT:
    assert row['rowmin']>=-1e-12 and row['rowsum_maxerr']<1e-10 and row['true_class_masserr']<1e-10
    assert row['class_column_maxerr']<1e-10 and row['max_danger_increase']<=1e-12 and row['half_cap_excess']<=1e-12
    assert row['float32_max_danger_increase']<=1e-12
    assert row['exposure']>=.2 and row['tv']>=.0005
    local.append(row)
   records.append(row)
  for name in ('tv','suppression','rms','exposure'):assert max(x[name] for x in local)-min(x[name] for x in local)<1e-10
  summary.append(dict(ds=ds,h=h,seed=seed,empirical_capacity=local[0]['suppression'],ratio_to_upper=info['ratio_to_upper']))
 hashes.extend((str(x.name),hashlib.sha256(x.read_bytes()).hexdigest()) for x in (p,o))
f=pd.DataFrame(records);assert len(f)==144
f.to_csv(H/'target_direct.csv',index=False)
pd.DataFrame(summary).to_csv(H/'target_capacity_direct.csv',index=False)
pd.DataFrame(sorted(set(hashes)),columns=['file','sha256']).to_csv(H/'target_input_sha.csv',index=False)
s=f[f.arm.isin(INT)]
print(s.groupby(['ds','arm'])[['suppression','exposure','oof_correct_suppression','oof_wrong_suppression','oof_correct_exposure','oof_wrong_exposure']].mean().to_string(float_format=lambda x:f'{x:.6f}'))
print('max violations',s[['rowsum_maxerr','true_class_masserr','class_column_maxerr','float32_classcol_maxerr','max_danger_increase','float32_max_danger_increase','half_cap_excess']].max().to_dict())

