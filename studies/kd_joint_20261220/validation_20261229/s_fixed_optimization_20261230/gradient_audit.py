"""Independent new-target gradient check at identical initialization, six prespecified minibatches. No fitting or held logits."""
from run import D,DS,LANES,SEEDS,N,BS,source,shared_init,ref,ah,st_hash
import json,sys
import numpy as np,pandas as pd,torch
def one(ds,lane,s):
 ep=D/'endpoints'/f'{ds}_{lane}_s{s}';fn=D/'gradient_audits'/f'{ep.name}.csv'
 if fn.is_file() or not (ep/'design.json').is_file():return False
 t,raw,x,e,qry,info=source(ds,lane);K=t.y.nunique();key=20+10*int(lane[1])+int(lane[2]);ids,v,states=ref.replay_inputs(x,key,s,N,K)
 share,actual=shared_init(t,ids,v,states,key,s,K);masks,views,wt,lr,init=share
 r=json.loads((ep/'design.json').read_text())
 assert r['ids_sha256']==ah(ids.numpy()) and r['views_sha256']==ah(v.numpy()) and r['dropout_sha256']==ah(masks.numpy()) and r['initial_state_sha256']==st_hash(init)
 with np.load(ep/'train_targets.npz',allow_pickle=False) as z:
  np.testing.assert_array_equal(z['row_id'],ids.numpy().ravel());np.testing.assert_array_equal(z['w'],actual.astype(float))
  qs={a:z[a].reshape(N,BS,K) for a in ('P6','M6','S6','Qhalf')}
 rows=[]
 for j in (0,99,299,599,899,1199):
  m=ref.Student('motion',K,width=2);m.load_state_dict(init);m.drop=ref.ReplayDropout(masks[j]);m.train()
  z=m(views[j]);params=list(m.named_parameters());gd={}
  for a,q in qs.items():
   loss=(wt[j]*torch.nn.functional.cross_entropy(z,torch.from_numpy(q[j]),reduction='none')).sum()/wt[j].sum()
   gg=torch.autograd.grad(loss,tuple(v for k,v in params),retain_graph=True)
   gd[a]={part:torch.cat([v.flatten() for (n,_),v in zip(params,gg) if n.startswith(part)]).double().numpy() for part in ['conv','head']}
  for part in ('conv','head'):
   P,M,S,Q=[gd[a][part] for a in ('P6','M6','S6','Qhalf')]
   v1=M-P;v2=S-M;v3=Q-M
   n1,n2,n3=[np.linalg.norm(a) for a in (v1,v2,v3)]
   rows.append(dict(ds=ds,lane=lane,seed=s,batch=j,part=part,base_grad_norm=np.linalg.norm(P),mass_delta_norm=n1,alloc_delta_norm=n2,half_alloc_delta_norm=n3,alloc_over_mass=n2/n1,half_over_alloc=n3/n2,cos_mass_alloc=(v1@v2)/(n1*n2),max_abs_error_half_relation=abs(v3-.5*v2).max()))
 assert len(rows)==12 and max(x['max_abs_error_half_relation'] for x in rows)<2e-6
 fn.parent.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(fn,index=False,float_format='%.12g');print('GRAD_AUDIT',fn.name,flush=True)
 return True
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 for ds in DS:
  for lane in LANES:
   for s in SEEDS:one(ds,lane,s)
if __name__=='__main__':main()
