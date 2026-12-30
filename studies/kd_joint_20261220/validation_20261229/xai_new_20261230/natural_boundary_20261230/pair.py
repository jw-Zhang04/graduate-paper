"""Phase 1: no prediction or model access. Freeze real pair identities and source calibration."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib,sys,zlib
from scipy.spatial.distance import cdist
D=Path(__file__).resolve().parent
S=D/'deliverable/06_static_recipient_probe/source'
L={'MOT':['down','up','walk','run','stand','sit'],'KU':['down','up','walk','run','stand','sit'],'AICOS':['walk','run','up','down','sit','stand'],'WISDM':['walk','run','stairs','sit','stand']}
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def sh(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def data(ds):
 t,e=[pd.read_csv(S/f'{ds}_{s}_source_rows.csv.gz') for s in ['train','eval']]
 r=json.loads((S/f'{ds}_receipt.json').read_text());X,Y=[np.load(D/'work/static_probe'/f'{ds}_{s}.npy') for s in ['t','e']]
 assert ah(X)==r['train_sha256'] and ah(Y)==r['eval_sha256'] and len(X)==len(t) and len(Y)==len(e)
 assert set(t['fold'])==set(e['fold'])=={1,2,3} and t.manifest_row.is_unique and e.manifest_row.is_unique and r['sensor_reads_h0']==0
 assert t.groupby('person').fold.first().to_dict()==e.groupby('person').fold.first().to_dict()
 for a in [t,e]:
  a['device']=a['name'].str.split('/').str[-1] if ds=='AICOS' else 'fixed'
  a['record']=a['name'] if ds=='AICOS' else a['file'] if ds=='KU' else a['trial'].astype(str) if ds=='MOT' else a['y'].astype(str)
 g=np.full(len(t),np.nan);h=np.full(len(e),np.nan)
 if ds in ('AICOS','MOT'):
  raw=np.load(D/'work/teacher_xai/MOT_source.npy').transpose(0,2,1) if ds=='MOT' else np.load(D/'work/pms17/AICOS_raw_train_6.npy')
  assert ah(raw)==r['physical_train_6_sha256']
  g=np.log(np.sqrt((raw[:,:,3:].astype('float64')**2).mean((1,2)))+1e-12)
  ix=t.set_index('manifest_row').index.get_indexer(e.paired_row);valid=e.paired_row.ge(0).to_numpy();assert (ix[valid]>=0).all()
  np.testing.assert_array_equal(t.iloc[ix[valid]][['person','y','fold','record','device']].to_numpy(),e.loc[valid,['person','y','fold','record','device']].to_numpy())
  key='start' if ds=='MOT' else 'start_ns';np.testing.assert_array_equal(t.iloc[ix[valid]][key],e.loc[valid,key])
  evraw=np.ascontiguousarray(raw[ix[valid],:,:3]);
  if ds=='MOT':assert ah(evraw)==r['physical_eval_3_sha256']
  else:
   ea=np.load(D/'work/pms17/AICOS_raw_eval_3.npy');assert ah(ea)==r['physical_eval_3_sha256'];np.testing.assert_array_equal(evraw,ea[valid])
  err=float(abs(X[ix[valid]]-Y[valid]).max());assert err<=2e-6,(ds,err);print('PHYSICAL_PAIR_ROUNDING',ds,err,flush=True);h[valid]=g[ix[valid]]
 return t,e,X,Y,g,h,r
def solve(x,aa,bb,mode,seed):
 if not len(aa) or not len(bb):return []
 c=cdist(x[aa].reshape(len(aa),-1).astype('d'),x[bb].reshape(len(bb),-1).astype('d'),'euclidean')/np.sqrt(300)
 if mode=='random':
  rng=np.random.default_rng(seed);n=min(len(aa),len(bb));return [(int(i),int(j),float(c[k,l])) for k,l in zip(rng.permutation(len(aa))[:n],rng.permutation(len(bb))[:n]) for i,j in [(aa[k],bb[l])]]
 idx=np.argsort((c if mode=='near' else -c).ravel(),kind='stable');used1=set();used2=set();out=[]
 for idx0 in idx:
  i,j=divmod(int(idx0),c.shape[1])
  if i in used1 or j in used2:continue
  used1.add(i);used2.add(j);out.append((int(aa[i]),int(bb[j]),float(c[i,j])))
  if len(out)==min(len(aa),len(bb)):break
 assert len(out)==min(len(aa),len(bb));return out
def pairs(ds,rows,waves,gyro,folds,kind):
 names=L[ds];cps=[('walk',s) for s in ['up','down','stairs'] if s in names]+[('sit','stand')]
 out=[]
 a0=rows[rows.fold.isin(folds)]
 for (person,device),frame in a0.groupby(['person','device'],sort=True):
  for an,bn in cps:
   a,b=names.index(an),names.index(bn);aa=np.sort(frame[frame.y==a].index.to_numpy());bb=np.sort(frame[frame.y==b].index.to_numpy())
   modes=['near'] if kind=='train' else ['near','far','random','same_a','same_b']
   for mode in modes:
    c1,c2=(aa[::2],aa[1::2]) if mode=='same_a' else (bb[::2],bb[1::2]) if mode=='same_b' else (aa,bb)
    seed=zlib.crc32(f'{ds}/{person}/{device}/{an}-{bn}/{mode}/20261230'.encode())
    for i,j,d in solve(waves,c1,c2,'near' if mode.startswith('same') else mode,seed):
     r1,r2=rows.iloc[i],rows.iloc[j];assert i!=j and r1.person==r2.person==person and r1.device==r2.device==device and r1.fold==r2.fold
     assert (r1.y,r2.y)==((a,a) if mode=='same_a' else (b,b) if mode=='same_b' else (a,b))
     out.append(dict(ds=ds,person=person,device=device,fold=int(r1.fold),classpair=an+'_'+bn,a=a,b=b,mode=mode,i=i,j=j,id_i=r1.manifest_row,id_j=r2.manifest_row,y_i=r1.y,y_j=r2.y,distance=d,gyro_distance=float(abs(gyro[i]-gyro[j])),same_record=(r1.record==r2.record)))
 return pd.DataFrame(out)
def main():
 P=[]; T=[]; A=[];foo={}
 for ds in L:
  t,e,X,Y,g,h,r=data(ds);foo[ds]={'source_train':len(t),'source_eval':len(e),'gyro_eval_valid':int(np.isfinite(h).sum()),'gyro_available_reason':'matched physical rows' if ds in ('MOT','AICOS') else 'no paired eval identity' if ds=='WISDM' else 'KU boundary only; physical gyro cache not present, no inferential gyro arm','train_sha256':ah(X),'eval_sha256':ah(Y)}
  for fold in [1,2,3]:
   tr=pairs(ds,t,X,g,[x for x in [1,2,3] if x!=fold],'train')
   val=pairs(ds,e,Y,h,[fold],'eval');assert set(tr.person).isdisjoint(val.person)
   tt=tr.groupby(['classpair','person'])[['distance','gyro_distance']].median().groupby('classpair').median()
   for cp,x in tt.iterrows():
    n=tr[tr.classpair==cp];T.append(dict(ds=ds,fold=fold,classpair=cp,close_threshold=x.distance,gyro_threshold=x.gyro_distance,source_pairs=len(n),source_people=n.person.nunique()))
   val['distance_threshold']=val.classpair.map(tt.distance);val['gyro_threshold']=val.classpair.map(tt.gyro_distance);assert val.distance_threshold.notna().all()
   val['close']=val.distance<=val.distance_threshold
   val['gyro_high']=np.where(np.isfinite(val.gyro_distance)&np.isfinite(val.gyro_threshold),(val.gyro_distance>=val.gyro_threshold).astype(float),np.nan)
   for _,sub in val.groupby(['person','device','classpair','mode']):
    assert len(set(sub.i)|set(sub.j))==len(sub)*2
   P.append(val)
   for cp,n in val.groupby(['classpair','mode']):
    A.append(dict(ds=ds,fold=fold,classpair=cp[0],mode=cp[1],pairs=len(n),people=n.person.nunique(),close_pairs=n.close.sum(),close_people=n[n.close].person.nunique(),gyro_pairs=n.gyro_high.notna().sum()))
  print('PAIRED',ds,flush=True)
 out=D/'frozen_pairs';out.mkdir(exist_ok=False)
 pd.concat(P,ignore_index=True).to_csv(out/'pair_ledger.csv.gz',index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
 pd.DataFrame(T).to_csv(out/'source_thresholds.csv',index=False,float_format='%.17g')
 pd.DataFrame(A).to_csv(out/'coverage.csv',index=False)
 (out/'RECEIPT.json').write_text(json.dumps({'inputs':foo,'protocol_sha256':sh(D/'PROTOCOL.md'),'pair_code_sha256':sh(D/'pair.py'),'files':{p.name:sh(p) for p in out.iterdir()},'predictions_read':False},indent=2))
 print('FROZEN',len(pd.concat(P)),flush=True)
if __name__=='__main__':main()
