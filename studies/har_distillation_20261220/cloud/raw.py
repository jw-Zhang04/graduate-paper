"""USC-HAD features and trial assignment for the teaching pilot."""
from pathlib import Path
import numpy as np
from zipfile import ZipFile
from scipy.io import loadmat
import urllib.request,hashlib,io,sys
P=Path(__file__).resolve().parent
def features(a):
 v=np.concatenate((a,np.linalg.norm(a,axis=-1,keepdims=True)),axis=-1)
 return np.concatenate((v.mean(2),v.std(2),v.min(2),v.max(2),*np.percentile(v,[25,50,75],axis=2),np.abs(np.diff(v,axis=2)).mean(2)),axis=-1).astype('float32')
def init():
 global X,G,shift,roles,Y,U
 file=P/'USC-HAD.zip'
 if not file.is_file():urllib.request.urlretrieve('https://sipi.usc.edu/had/USC-HAD.zip',file)
 assert hashlib.sha256(file.read_bytes()).hexdigest()=='7b9c1ff39aa5a7055656aa2dbdbb17283a9f1abcf467a8605ec5315b67111341'
 raw=[];people=[];ys=[]
 with ZipFile(file) as z:
  for p,l in np.ndindex(14,12):
   if (p+1,l+1) in {(14,3),(3,8),(5,8)}:continue
   for tr in [1,2,3]:
    mat=loadmat(io.BytesIO(z.read(f'USC-HAD/Subject{p+1}/a{l+1}t{tr}.mat')),squeeze_me=True)
    assert int(mat['subject'])==p+1 and int(mat.get('activity_number',mat.get('activity_numbr')))==l+1 and int(mat['trial'])==tr
    v=mat['sensor_readings'];a=len(v)//2-300
    raw.append(v[a:a+600]);people.append(p);ys.append(l)
 U=np.array(people);Y=np.array(ys)
 raw=np.stack(raw);assert raw.shape==(495,600,6)
 ac=raw[:,:,:3].reshape(-1,3,200,3);gy=raw[:,:,3:]
 f=features(ac)
 f/=np.sqrt((f[:,:,:3]**2+f[:,:,4:7]**2).mean(axis=-1,keepdims=True))
 mu=ac.mean(2,keepdims=True)
 X=np.stack((f,features(ac-mu),features(ac-mu+mu/np.linalg.norm(mu,axis=-1,keepdims=True))))
 G=[features(gy.reshape(-1,3,200,3)),features(np.stack([gy[:,i:i+400] for i in (0,100,200)],1))]
 shift=features(np.stack([gy[:,i:i+200] for i in [199,201]],1))
 rng=np.random.default_rng(14422)
 order=np.array([rng.permutation(row) for row in np.arange(495).reshape(-1,3)])
 roles=np.stack([np.roll(order,k,axis=1).T for k in range(3)])
 for axis in range(3):assert np.array_equal(np.sort(roles[:,axis].ravel()),np.arange(495))
