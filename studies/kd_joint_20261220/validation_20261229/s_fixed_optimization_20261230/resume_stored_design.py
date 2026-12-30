"""Recovery-only runner for a verified exact original train_targets.npz and frozen design. Same train() and same PRNG streams; never invent missing targets."""
import argparse,json,numpy as np
from run import DS,LANES,SEEDS,torch,source,ref,N,BS,D,ah,sha,st_hash,pack,jwrite,shared_init,train,ARMS
def main():
 p=argparse.ArgumentParser();p.add_argument('ds',choices=DS);p.add_argument('lane',choices=LANES);p.add_argument('seed',type=int,choices=SEEDS);a=p.parse_args();ds,lane,s=a.ds,a.lane,a.seed
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 ep=D/'endpoints'/f'{ds}_{lane}_s{s}'
 if (ep/'COMPLETE.json').exists():raise SystemExit('Already complete; use checkpoint.py to verify')
 r=json.loads((ep/'design.json').read_text());assert r['torch']==str(torch.__version__)=='2.7.1+cpu' and r['trainer_sha256']==sha(D/'run.py') and r['protocol_sha256']==sha(D/'PROTOCOL.md') and r['native_recipe_sha256']==sha(__import__('pathlib').Path(ref.__file__)) and r['target_pack_sha256']==sha(ep/'train_targets.npz') and not r['outer_h0_opened']
 t,raw,x,e,qry,rc=source(ds,lane);K=t.y.nunique();key=20+10*int(lane[1])+int(lane[2]);assert r['train_matrix_sha256']==ah(x.numpy()) and r['query_matrix_sha256']==ah(qry.numpy()) and r['query_people']==sorted(set(e.person)) and r['train_people']==sorted(set(t.person)) and set(e.person).isdisjoint(t.person)
 ids,v,states=ref.replay_inputs(x,key,s,N,K);sh,actual=shared_init(t,ids,v,states,key,s,K);assert r['ids_sha256']==ah(ids.numpy()) and r['dropout_sha256']==ah(sh[0].numpy()) and r['views_sha256']==ah(v.numpy()) and r['initial_state_sha256']==st_hash(sh[-1])
 with np.load(ep/'train_targets.npz',allow_pickle=False) as q:
  np.testing.assert_array_equal(q['row_id'],ids.numpy().ravel());np.testing.assert_array_equal(q['w'],actual.astype(float));qs={k:q[k] for k in ARMS}
  assert abs((qs['Qhalf'].astype(float)-qs['M6'])-.5*(qs['S6'].astype(float)-qs['M6'])).max()<5e-8
 zz={arm:train(sh,qs,arm,qry,K,ep,ds,lane,s) for arm in ARMS}
 pack(ep/'validation_logits.npz',original_window_id=e.manifest_row.to_numpy(),person=e.person.to_numpy(),y=e.y.to_numpy(),**zz)
 jwrite(ep/'COMPLETE.json',dict(models=len(ARMS),updates=N*len(ARMS),ds=ds,lane=lane,seed=s,logits_sha256=sha(ep/'validation_logits.npz'),target_pack_sha256=sha(ep/'train_targets.npz')))
 print('CELL_COMPLETE',ep.name,flush=True)
if __name__=='__main__':main()
