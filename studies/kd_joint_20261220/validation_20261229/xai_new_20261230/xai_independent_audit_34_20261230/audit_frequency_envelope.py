import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np,zipfile,io
from pathlib import Path
B=Path.cwd();N=B/'natural_boundary_20261230';D=B/'validation_20261229/xai_new_20261230/concept_frequency';S=N/'deliverable/06_static_recipient_probe/source'
z=zipfile.ZipFile(B/'HAR_20261230_七小时研究_新增数据与复算统一交接.zip');p=np.load(N/'work/teacher_xai/MOT_source.npy',mmap_mode='r');X=np.load(N/'work/static_probe/MOT_t.npy',mmap_mode='r');Y=np.load(N/'work/static_probe/MOT_e.npy',mmap_mode='r')
t,e=[pd.read_csv(S/f'MOT_{r}_source_rows.csv.gz') for r in ['train','eval']];F=pd.read_csv(D/'frequency_summary/band_query.csv.gz')
norm=lambda x:x/np.maximum(np.sqrt(np.mean(x*x,axis=(1,2),keepdims=True)),1e-12)
rms=lambda x:np.sqrt(np.mean(x*x,axis=(1,2)))
bands=[np.array([0]),np.arange(1,3),np.arange(3,9),np.arange(9,51)]
def descriptor(a):
  a=a.astype('d');mag=np.linalg.norm(a,axis=1);d=np.diff(a,axis=2);j=np.sqrt(np.mean(np.sum(d*d,axis=1),axis=1))
  dot=np.einsum('nct,nct->nt',a[:,:,:-1],a[:,:,1:]);cos=dot/(mag[:,:-1]*mag[:,1:]+1e-9)
  v=a-a.mean(2,keepdims=True);cov=np.einsum('nct,ndt->ncd',v,v);eig=np.linalg.eigvalsh(cov);frac=eig[:,-1]/np.maximum(eig.sum(1),1e-9)
  ps=np.abs(np.fft.rfft(a.astype('float32'),norm='ortho'))**2;ps[:,:,1:-1]*=2;ps=ps.sum(1)
  return np.column_stack((mag.mean(1),mag.std(1),j,np.mean(1-np.clip(cos,-1,1),axis=1),frac,*[ps[:,b].sum(1)/ps.sum(1) for b in bands]))
maxdose=0;passed=0;total=0
for h in (1,2,3):
 lane='T'+''.join(str(i) for i in (1,2,3) if i!=h)+f'_V{h}'
 file='09_student_xai/frozen_queries.csv' if h==3 else f'16_student_xai_remaining/cells/MOT_{lane}_s24101/frozen_queries.csv'
 q=pd.read_csv(io.BytesIO(z.read(file))).sort_values('native_eval_row')
 xx=Y[pd.Index(e.manifest_row).get_indexer(q.native_eval_row)]
 yy=norm(np.asarray(p[q.R2_raw_index,:3,:],dtype='f'))
 spec=np.fft.rfft(yy-xx,norm='ortho');ds=np.stack([np.fft.irfft(spec*np.isin(np.arange(51),b)[None,None,:],n=100,norm='ortho') for b in bands],axis=1)
 target=.8*np.stack([rms(norm(xx+ds[:,j])-xx) for j in range(4)],axis=1).min(1)
 g=t.fold!=h;train=descriptor(X[g]);labels=t.loc[g,'y'].to_numpy();y=q.y.to_numpy()
 lo=np.stack([np.quantile(train[labels==i],.01,axis=0) for i in y]);hi=np.stack([np.quantile(train[labels==i],.99,axis=0) for i in y])
 gates=[]
 for b in range(4):
  left=np.zeros(len(xx));right=np.ones(len(xx))
  for _ in range(30):
   k=(left+right)/2
   out=norm(xx+k[:,None,None]*ds[:,b]);dose=rms(out-xx)
   left=np.where(dose<target,k,left);right=np.where(dose>=target,k,right)
  out=norm(xx+((left+right)/2)[:,None,None]*ds[:,b]);d=descriptor(out);gate=((d>=lo-1e-9)&(d<=hi+1e-9)).all(1);gates.append(gate)
  ff=F[(F.h==h)&(F.seed==24101)&(F.arm=='LS10')&(F.band==b)].sort_values('native')
  maxdose=max(maxdose,float(abs(rms(out-xx)-ff.dose).max()))
  np.testing.assert_array_equal(gate,ff.empirical_gate)
  total+=len(gate)
 passed+=int(np.stack(gates,axis=1).all(1).sum())
print('independent physical variant envelopes',total,'allband',passed,'dose maxerr',maxdose)
