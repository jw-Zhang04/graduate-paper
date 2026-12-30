"""Read only the exact whitelisted CPU 25K format; no torch/pickle globals executed."""
import io,zipfile,collections,pickle
import numpy as np
def tensor(st,offset,size,stride,*x):
 arr=np.ndarray(shape=tuple(size),dtype=st.dtype,buffer=st,offset=int(offset)*st.itemsize,strides=tuple(int(j)*st.itemsize for j in stride));return arr
def read_state(buf):
 z=zipfile.ZipFile(io.BytesIO(buf)); name=next(n for n in z.namelist() if n.endswith('/data.pkl')); prefix=name[:-8]
 assert z.read(prefix+'byteorder')==b'little'
 class R(pickle.Unpickler):
  def find_class(self,m,n):
   return {('torch','FloatStorage'):'<f4',('torch','LongStorage'):'<i8',('torch._utils','_rebuild_tensor_v2'):tensor,('collections','OrderedDict'):collections.OrderedDict}[(m,n)]
  def persistent_load(self,q):
   kind,dtype,key,device,N=q; assert kind=='storage' and device=='cpu';a=np.frombuffer(z.read(prefix+'data/'+key),dtype=dtype);assert len(a)==N;return a
 return R(io.BytesIO(z.read(name))).load()
def forward(x,st,batch=64):
 """x normalized native (B,3,100), st=read_state(PT_bytes)['state_dict']; returns pooled (B,128), logits."""
 out=[]
 for i in range(0,len(x),batch):
  a=np.ascontiguousarray(x[i:i+batch],dtype='f'); n=lambda v:np.sqrt(np.sum(v*v,axis=1,keepdims=True))
  a=np.concatenate((a,n(a),np.pad(n(np.diff(a,axis=-1)),((0,0),(0,0),(1,0)))),axis=1)
  for k in (0,3,6):
   w=st[f'conv.{k}.weight'];f=lambda v:st[f'conv.{k+1}.{v}'][None,:,None]; kn=w.shape[-1];t=np.lib.stride_tricks.sliding_window_view(np.pad(a,((0,0),(0,0),(kn//2,kn//2))),kn,axis=-1)[:,:,::2,:]
   q=t.transpose(0,2,1,3); mm=np.ascontiguousarray(q.reshape(q.shape[0]*q.shape[1],-1))@w.reshape(w.shape[0],-1).T
   a=mm.reshape(q.shape[0],q.shape[1],-1).transpose(0,2,1);a=np.maximum((a-f('running_mean'))/np.sqrt(f('running_var')+1e-5)*f('weight')+f('bias'),0)
  out.append(np.concatenate([a.mean(-1),a.max(-1)],1))
 h=np.concatenate(out);return h,h@st['head.weight'].T+st['head.bias']
