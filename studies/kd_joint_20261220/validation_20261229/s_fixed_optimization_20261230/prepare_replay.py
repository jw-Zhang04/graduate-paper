"""Source-only physical-array reconstruction from exact public release archives. No eval scores read."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import numpy as np,pandas as pd,hashlib,json,sys
D=Path(__file__).resolve().parent
BASE=D.parent
S=BASE/'deliverable/06_static_recipient_probe/source'
DATA=BASE/'data'
FILENAMES={'MOT':'MotionSense_A_DeviceMotion.zip','AICOS':'AICOS-HAR_24304932_leg.zip','WISDM':'WISDM_507.zip'}
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def norm(a):
 a=a[:,:,:3]
 return (a/np.sqrt((a*a).mean((1,2),keepdims=True))).transpose(0,2,1).copy()
def sample(t,x,start):
 n=2_000_000_000;i,j=np.searchsorted(t,[start,start+n]);s=t[i:j]-start
 assert j-i>=32 and np.diff(s,prepend=0,append=n).max()<=150_000_000
 return np.stack([np.interp(np.arange(100)*20_000_000,s,v) for v in x[i:j].T],axis=1)
def loadmeta(ds):
 t,e=[pd.read_csv(S/f'{ds}_{mode}_source_rows.csv.gz') for mode in ('train','eval')]
 r=json.loads((S/f'{ds}_receipt.json').read_text())
 assert len(t)==r['train_size'] and len(e)==r['eval_size'] and set(t.person)==set(e.person)==set(r['source_people'])
 assert t.manifest_row.is_unique and e.manifest_row.is_unique and set(t.fold)==set(e.fold)=={1,2,3} and r['sensor_reads_h0']==0
 assert t.groupby('person').fold.nunique().eq(1).all() and e.groupby('person').fold.nunique().eq(1).all()
 pd.testing.assert_series_equal(t.groupby('person').fold.first(),e.groupby('person').fold.first())
 return t,e,r
def create(ds):
 t,e,r=loadmeta(ds)
 src=DATA/FILENAMES[ds]
 assert sha(src)==r['raw_archive'],f'{ds} raw archive checksum'
 tr=np.empty((len(t),100,6),'f');ev=np.empty((len(e),100,3),'f');opened=[]
 start_ns=np.full(len(t),-1,dtype='int64')
 with ZipFile(src) as z:
  if ds=='MOT':
   names=('dws','ups','wlk','jog','std','sit')
   # Original base_ce/compact/pools.py builds np.stack(float64 column-major windows).astype(float32).
   # Preserve the historical (N,C,T) storage layout for RMS and feature rounding.
   for (p,y,trial),ix in t.groupby(['person','y','trial']).indices.items():
    assert p in r['source_people'];opened.append(p)
    a0=pd.read_csv(z.open(f'A_DeviceMotion_data/{names[y]}_{trial}/sub_{p}.csv'))
    a=sum(a0[[f'{k}.{c}' for c in 'xyz']].to_numpy() for k in ('gravity','userAcceleration'))
    np.testing.assert_array_equal(a0.iloc[:,0],np.arange(len(a0)))
    a=np.c_[a,a0[[f'rotationRate.{c}' for c in 'xyz']].to_numpy()]
    for i in ix:tr[i]=a[t.start.iat[i]:t.start.iat[i]+100]
   tr=tr.transpose(0,2,1).copy().transpose(0,2,1)
   idx=pd.Index(t.manifest_row).get_indexer(e.paired_row)
   assert idx.min()>=0
   ev=np.ascontiguousarray(tr[:,:,:3][idx])
   start_ns=t.start.to_numpy(dtype='int64')*20_000_000
  elif ds=='AICOS':
   for (p,rec),ix in e.groupby(['person','name']).indices.items():
    assert int(rec.split('/')[0][1:])==p and p in r['source_people']
    def sensor(a):
     opened.append(p);v=np.loadtxt(z.open('AICOS-HAR/'+rec+'/'+a+'.txt'),delimiter=',',ndmin=2);assert np.isfinite(v).all() and np.min(np.diff(v[:,0]))>=0
     ts,idx,nn=np.unique(np.rint(v[:,0]).astype('int64'),return_index=True,return_counts=True)
     return ts,np.add.reduceat(v[:,1:],idx,axis=0)/nn[:,None]
    ta,xa=sensor('Accelerometer')
    for i in ix:ev[i]=sample(ta,xa,e.start_ns.iat[i])
    ti=np.flatnonzero(t.name.eq(rec).to_numpy())
    if len(ti):
     tg,xg=sensor('Gyroscope')
     for i in ti:
      s=t.start_ns.iat[i];start_ns[i]=s;tr[i]=np.c_[sample(ta,xa,s),sample(tg,xg,s)]
  elif ds=='WISDM':
   for p in sorted(t.person.unique()):
    assert p in r['source_people']
    def rec(a):
     opened.append(p)
     v=pd.read_csv(BytesIO(z.read(f'wisdm-dataset/raw/phone/{a}/data_{p}_{a}_phone.txt').replace(b';',b'')),names=['id','act','time','x','y','z'])
     assert v.id.eq(p).all()
     return {c:i[['time','x','y','z']].drop_duplicates() for c,i in v[v.act.isin(list('ABCDE'))].groupby('act')}
    ac,gy=rec('accel'),rec('gyro')
    for y,c in enumerate('ABCDE'):
     ta=ac[c].time.to_numpy();tg=gy[c].time.to_numpy();xa=ac[c].values[:,1:];xg=gy[c].values[:,1:];st=max(ta[0],tg[0]);assert (np.diff(ta)>0).all() and (np.diff(tg)>0).all()
     for i in np.flatnonzero(((t.person==p)&(t.y==y)).to_numpy()):
      s=st+t.window.iat[i]*2_000_000_000;start_ns[i]=s;tr[i]=np.c_[sample(ta,xa,s),sample(tg,xg,s)]
     for i in np.flatnonzero(((e.person==p)&(e.y==y)).to_numpy()):ev[i]=sample(ta,xa,e.start_ns.iat[i])
  else:raise ValueError(ds)
 assert set(opened)==set(r['source_people']) and np.isfinite(tr).all() and np.isfinite(ev).all()
 ok=e.paired_row.ge(0);ix=pd.Index(t.manifest_row).get_indexer(e.loc[ok,'paired_row'])
 assert not len(ix) or ix.min()>=0
 np.testing.assert_array_equal(ev[ok],tr[ix,:,:3]);np.testing.assert_array_equal(e.loc[ok,['person','y']].values,t.iloc[ix][['person','y']].values)
 got=dict(physical_train_6_sha256=ah(tr),physical_eval_3_sha256=ah(ev),physical_train_strides=list(tr.strides),train_sha256=ah(norm(tr)),eval_sha256=ah(norm(ev)))
 print(ds,got,flush=True)
 assert all(v==r[k] for k,v in got.items()),('receipt mismatch',ds,got,r)
 # Replay portability only: missing normalized cache may be produced after exact stored hash check above.
 ncache=BASE/'work/static_probe';ncache.mkdir(parents=True,exist_ok=True)
 for side,a in [('t',norm(tr)),('e',norm(ev))]:
  cp=ncache/f'{ds}_{side}.npy'
  if not cp.exists():np.save(cp,a)
  np.testing.assert_array_equal(a,np.load(cp))
 W=D/'prepared';W.mkdir(exist_ok=True)
 # For MOT, save raw train with original column-major within-window storage explicitly and restore view before use.
 np.save(W/f'{ds}_raw.npy',tr.transpose(0,2,1) if ds=='MOT' else tr)
 np.save(W/f'{ds}_eval.npy',ev)
 np.save(W/f'{ds}_starts.npy',start_ns)
 (W/f'{ds}_receipt.json').write_text(json.dumps(dict(**got,ds=ds,source_people=sorted(set(map(int,opened))),train_rows=len(t),eval_rows=len(e),verified_raw_archive=r['raw_archive'],source_ledger_hashes={a:sha(S/f'{ds}_{a}_source_rows.csv.gz') for a in ('train','eval')},outer_h0_sensor_or_labels_opened=False),indent=2))
 print('PREPARED',ds,flush=True)
if __name__=='__main__':
 for ds in sys.argv[1:]:create(ds)
