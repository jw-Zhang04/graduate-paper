import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import pandas as pd,numpy as np,zipfile,io,json,hashlib,sys
B=Path.cwd();D=B/'idea6_certificate';N=B/'natural_boundary_20261230';S=N/'deliverable/06_static_recipient_probe/source'
x=pd.read_csv(D/'certificates.csv.gz');a=pd.read_csv(D/'input_replay_audit.csv');r=pd.read_csv(D/'paired_contrasts.csv')
assert len(a)==168 and len(x)==25872 and not x.duplicated(['ds','native','seed','arm']).any()
assert set(x.seed)=={24101,24102} and set(x.h)=={1,2,3}
assert x.groupby(['ds','native']).size().eq(14).all()
assert x.groupby(['ds','native'])[['person','y','h']].nunique().eq(1).all().all()
assert (x.cert==1).all() and (x.k==x['mask'].apply(lambda m:int(m,16).bit_count())).all()
assert (x.lower==x.pair_k.apply(lambda t:max(map(int,t.split('/'))))).all()
assert ((x.k-x.lower)==x.gap).all() and (x.cert_margin>1e-7).all() and (x.witness_margin<=1e-7).all()
assert ((x.random_success*32).round()==x.random_success*32).all()
assert all(int(m,16)&(1<<int(k)) for m,k in zip(x['mask'],x['drop']))
arms='LS10 P3 M3 S3 P6 M6 S6'.split()
sha=lambda arr:hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
pick=lambda df,ds,mode,k:df.assign(hash=df.manifest_row.map(lambda i:hashlib.sha256(f'cert6v1|{ds}|{mode}|{i}'.encode()).digest())).sort_values('hash').groupby(['person','y']).head(k).sort_index()
fund={}
for ds in ['AICOS','MOT','WISDM','KU']:
 z=zipfile.ZipFile(B/('HAR07_full.zip' if ds in ['MOT','KU'] else 'HAR17_full.zip'));prefix=z.namelist()[0].split('/')[0]
 t,e=[pd.read_csv(S/f'{ds}_{s}_source_rows.csv.gz') for s in ['train','eval']]
 inp=json.loads((S/f'{ds}_receipt.json').read_text())
 train,eval=[np.load(N/f'work/static_probe/{ds}_{s}.npy',mmap_mode='r') for s in ['t','e']]
 assert sha(train)==inp['train_sha256'] and sha(eval)==inp['eval_sha256']
 for h in (1,2,3):
  m=e[e.fold==h];tt=t[t.fold!=h]
  assert set(m.person).isdisjoint(tt.person)
  q=pick(m,ds,'q',4);d=pick(tt,ds,'d',8);tg='T'+''.join(str(k) for k in (1,2,3) if k!=h)+f'_V{h}'
  fund[(ds,h)]=(d,q)
  for seed in [24101,24102]:
   path=f'{prefix}/endpoints/{ds}_{tg}_s{seed}'
   with np.load(io.BytesIO(z.read(path+'/all_source_validation_logits.npz')),allow_pickle=False) as pack:
    np.testing.assert_array_equal(pack['native_eval_row'],m.manifest_row);np.testing.assert_array_equal(pack['person'],m.person);np.testing.assert_array_equal(pack['y'],m.y)
    for arm in arms:
     rows=x[(x.ds==ds)&(x.h==h)&(x.seed==seed)&(x.arm==arm)].sort_values('native')
     order=q.sort_values('manifest_row');np.testing.assert_array_equal(rows.native,order.manifest_row);np.testing.assert_array_equal(rows.person,order.person);np.testing.assert_array_equal(rows.y,order.y)
     logits=pack[arm][m.index.get_indexer(order.index)]
     np.testing.assert_array_equal(rows.pred,logits.argmax(1));np.testing.assert_array_equal(rows.correct,rows.pred==rows.y)
     margin=np.sort(logits,axis=1)[:,-1]-np.sort(logits,axis=1)[:,-2]
     np.testing.assert_allclose(rows.margin,margin,atol=1e-5,rtol=0)
     audit=a[(a.ds==ds)&(a.h==h)&(a.seed==seed)&(a.arm==arm)].iloc[0]
     assert audit.donors==len(d) and audit.queries==len(q) and audit.d_ids_sha==sha(d.manifest_row.to_numpy('int64')) and audit.q_ids_sha==sha(q.manifest_row.to_numpy('int64'))
     assert audit.train_sha==sha(train[tt.index]) and audit.eval_sha==sha(eval[m.index])
     assert audit.weights_sha==hashlib.sha256(z.read(path+'/'+arm+'.pt')).hexdigest()
# independent all-strata paired differences and precise bootstrap checks (same frozen generator)
q=x.pivot(index=['ds','person','native','seed'],columns='arm',values='k');c=x.pivot(index=['ds','person','native','seed'],columns='arm',values='correct')
pairs={s:frozenset(s.split('-')) for s in r.contrast.unique() if '-' in s and s.count('-')==1}
maxerr=0; checked=0
for row in r.itertuples():
 if row.contrast=='axis_interaction_M_P': v=q.M6-q.P6-q.M3+q.P3
 elif row.contrast=='axis_interaction_S_M': v=q.S6-q.M6-q.S3+q.M3
 else:
  u,w=row.contrast.split('-');v=q[u]-q[w]
  if row.stratum=='both_correct':v=v[(c[u]==1)&(c[w]==1)]
  if row.stratum=='both_wrong':v=v[(c[u]==0)&(c[w]==0)]
  if row.stratum=='discordant':v=v[c[u]!=c[w]]
 ls=['AICOS','MOT','WISDM'] if row.scope=='MAIN' else [row.scope]
 v=v[v.index.get_level_values('ds').isin(ls)]
 g=v.groupby(['ds','person']).mean()
 assert len(g)==row.people and len(v)==row.window_seed_rows
 arr=[g.xs(ds).to_numpy() for ds in ls]
 expect=np.mean([y.mean() for y in arr]);rng=np.random.default_rng(20261230)
 draws=np.mean([rng.choice(y,(3000,len(y)),replace=True).mean(1) for y in arr],0)
 er=max(abs(expect-row.delta),abs(np.quantile(draws,.025)-row.lo),abs(np.quantile(draws,.975)-row.hi));maxerr=max(er,maxerr);checked+=1
assert maxerr<1e-7
# all counterexample donor memberships
w=json.loads((D/'witnesses.json').read_text())
for e in w:
 d,q=fund[(e['ds'],e['h'])];assert e['native'] in set(q.manifest_row)
 v=x[(x.ds==e['ds'])&(x.h==e['h'])&(x.seed==e['seed'])&(x.arm==e['arm'])&(x.native==e['native'])].iloc[0]
 assert e['c']==v.pred and e['rival']==v.witness_rival and e['removed_channel']==v['drop'] and e['k']==v.k and len(e['donor_native_rows_by_channel'])==64 and e['adversarial_pred']!=v.pred
 assert abs(e['margin_after']-v.witness_margin)<2e-7 and abs(e['margin_before']-v.cert_margin)<2e-7
 assert all(y=='query' or y in set(d.manifest_row) for y in e['donor_native_rows_by_channel'])
# independent direct calculation on one archived witness each dataset, only selected donor/query observations (not full model corpus).
sys.path.insert(0,str(D))
from np_student import read_state
def own_forward(a,st):
 a=a.astype('float32'); n=lambda v:np.linalg.norm(v,axis=1)[:,None,:]
 a=np.concatenate([a,n(a),np.pad(n(a[:,:,1:]-a[:,:,:-1]),((0,0),(0,0),(1,0)))],1)
 for k in (0,3,6):
  W=st[f'conv.{k}.weight']; pad=W.shape[-1]//2
  padded=np.pad(a,((0,0),(0,0),(pad,pad)))
  out=np.zeros((len(a),W.shape[0],(a.shape[2]+1)//2),dtype='float32')
  for j in range(W.shape[-1]):
   out+=np.einsum('bcq,fc->bfq',padded[:,:,j:j+2*out.shape[-1]:2],W[:,:,j])
  m=st[f'conv.{k+1}.running_mean'][None,:,None];v=st[f'conv.{k+1}.running_var'][None,:,None];g=st[f'conv.{k+1}.weight'][None,:,None];b=st[f'conv.{k+1}.bias'][None,:,None]
  a=np.maximum((out-m)/np.sqrt(v+1e-5)*g+b,0)
 return np.stack([a.mean(-1),a.max(-1)],axis=1).astype('float64')
wchecks=[]
for e in [v for v in w if v['arm']=='S6']:
 ds=e['ds'];h=e['h'];seed=e['seed'];q=e['native'];d,qq=fund[(ds,h)]
 z=zipfile.ZipFile(B/('HAR07_full.zip' if ds in ['MOT','KU'] else 'HAR17_full.zip'));prefix=z.namelist()[0].split('/')[0]
 tg='T'+''.join(str(k) for k in (1,2,3) if k!=h)+f'_V{h}';path=f'{prefix}/endpoints/{ds}_{tg}_s{seed}/S6.pt';st=read_state(z.read(path))['state_dict']
 sel=e['donor_native_rows_by_channel']; ids=sorted({i for i in sel if i!='query'})
 xn=np.load(N/f'work/static_probe/{ds}_t.npy',mmap_mode='r');yn=np.load(N/f'work/static_probe/{ds}_e.npy',mmap_mode='r')
 Dq=d.set_index('manifest_row');Qq=qq.set_index('manifest_row')
 ididx=dict(zip(d.manifest_row,d.index));qidx=dict(zip(qq.manifest_row,qq.index))
 inp=np.concatenate([xn[[ididx[i] for i in ids]],yn[[qidx[q]]]])
 pooled=own_forward(inp,st);rd={n:i for i,n in enumerate(ids)};rd['query']=len(ids)
 mix=np.stack([pooled[rd[v],:,j] for j,v in enumerate(sel)],axis=1)
 out=st['head.weight'].astype('d')@mix.ravel()+st['head.bias'].astype('d')
 after=float(out[e['c']]-out[e['rival']]); assert out.argmax()!=e['c'] and abs(after-e['margin_after'])<1e-5,(ds,after,e['margin_after'])
 wchecks.append(dict(ds=ds,expected=e['margin_after'],recalc=after,abs_error=abs(after-e['margin_after']),actual_adversarial_class=int(out.argmax()),historical_class=e['c'],donor_query_rows=len(inp)))
print(json.dumps(dict(n_certificate_rows=len(x),n_people=x.groupby('ds').person.nunique().to_dict(),unique_windows=x.groupby('ds').native.nunique().to_dict(),n_audit=len(a),n_aggregates_checked=checked,max_aggregate_error=maxerr,n_stored_witnesses=len(w),independent_head_witness_checks=wchecks,max_original_replay_error=float(a.maxerr.max())),indent=2))
