import os, json, hashlib, itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import f1_score
VAL=Path('studies/kd_joint_20261220/validation_20261229')
ROOT=VAL/'cross_field_pilot_20261230/ipf'
OUT=ROOT.parent/'independent_review'
LABELS={'AICOS':['walk','run','up','down','sit','stand'],'KU':['down','up','walk','run','stand','sit'],'MOT':['down','up','walk','run','stand','sit'],'WISDM':['walk','run','stairs','sit','stand']}
DS=list(LABELS); ORDER=['AICOS','KU','MOT','WISDM','equal']
SEEDS=[24101,24102]; LANES=[(1,2,3),(1,3,2),(2,3,1)]
BASE=['LS10','LowKD10','Prior3','Prior6']; NEW=['R63','R36','E33','E36']; ARMS=BASE+NEW
meta_cols=['ds','pair','v','seed','person','n']
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def digest_many(paths):
 h=hashlib.sha256()
 for p in sorted(paths,key=lambda x:x.as_posix()):
  h.update(p.name.encode());h.update(p.read_bytes())
 return h.hexdigest()
def require(condition,msg):
 if not condition: raise RuntimeError(msg)
def H(P,pi):
 off=~np.eye(len(pi),dtype=bool)
 n=-np.sum((pi[:,None]*P)[off]*np.log(P[off]))
 return float(n)
def source_ev(ds,mapping):
 source=VAL.parent/('independent_20261222/results/evaluation.csv' if ds=='AICOS' else f'selection/results/{ds}/evaluation.csv.gz')
 ids=pd.read_csv(source,usecols=['person']).person
 keep=ids.isin(mapping.index).to_numpy()
 ev=pd.read_csv(source,skiprows=(np.flatnonzero(~keep)+1).tolist())
 np.testing.assert_array_equal(ev.person,ids[keep])
 ev['fold']=ev.person.map(mapping)
 require(set(ev.fold)=={1,2,3},('not source only',ds))
 return ev
expected={f'{d}_T{i}{j}_V{v}_s{s}' for d in DS for i,j,v in LANES for s in SEEDS}
CORR=ROOT/'corrections/MOT_native_layout'
active_paths={d:(CORR if d=='MOT' else ROOT) for d in DS}
codehashes={}
for folder in [ROOT,CORR]:
 selected={stem for stem in expected if active_paths[stem.split('_')[0]]==folder}
 for path,ext in [(folder/'shards','.npz'),(folder/'shards','.json'),(folder/'designs','.npz')]:
  found={f.stem for f in path.glob('*'+ext)}
  if folder==ROOT:found={stem for stem in found if not stem.startswith('MOT_')}
  require(found==selected,('active matrix incomplete or unexpected',path))
 names=['PROTOCOL.md','pilot_run.py','design.py','source_only.py','preflight.py']+(['mot_native.py'] if folder==CORR else [])
 ch=digest_many([ROOT/x for x in names])
 freeze=json.loads((folder/'frozen_implementation.json').read_text(encoding='utf-8'))
 require(freeze['pilot_digest']==ch,'frozen pilot code mismatch')
 codehashes[str(folder.relative_to(ROOT))]=ch
layout=json.loads((CORR/'source_native_layout.json').read_text(encoding='utf-8'))
require(layout['no_held_h0_data'] and layout['raw_accel_storage_equal_to_separate_native_three_axis'] and layout['query_exactly_matches_native_three_axis_path'] and layout['raw_byte_strides']==[2400,4,400], 'MOT native-layout preflight not certified')
folds=pd.read_csv(VAL.parent/'mechanism_20261222/projection/boundary/matched/folds.csv')
covers=[];levels=[];pairs=[];parts=[];hashes=[];max_math=dict(row=0.,margin=0.,log=0.,entropy=0.);f1_error=0.;exact_cells=0;reuse_count=0;fit_count=0; nwin=0
for ds in DS:
 active=active_paths[ds];codehash=codehashes[str(active.relative_to(ROOT))]
 labels=LABELS[ds]; k=len(labels); dmask=~np.eye(k,dtype=bool); one=np.eye(k)
 ij=np.where(dmask);X=np.c_[np.eye(k)[ij[0]],np.eye(k)[ij[1]]]
 mapping=folds.loc[(folds.ds==ds)&(folds.fold!=0)].set_index('person').fold
 ev=source_ev(ds,mapping);nwin+=len(ev)
 require(set(ev.y)==set(range(k)),('native class mapping',ds))
 walks=labels.index('walk'); stairs=[j for j,x in enumerate(labels) if x in ['up','down','stairs']];sit=labels.index('sit');stand=labels.index('stand')
 for i,j,v in LANES:
  idx=np.flatnonzero(ev.fold.to_numpy()==v);held=ev.iloc[idx]
  for seed in SEEDS:
   stem=f'{ds}_T{i}{j}_V{v}_s{seed}';npz=active/'shards'/(stem+'.npz');design=active/'designs'/(stem+'.npz');receipt=active/'shards'/(stem+'.json')
   md=json.loads(receipt.read_text(encoding='utf-8'))
   require(md['file_sha256']==sha(npz) and md['design_sha256']==sha(design) and md['runner_digest']==codehash,('file/code hash discrepancy',stem))
   require(md['ds']==ds and md['pair']==[i,j] and md['v']==v and md['seed']==seed,('receipt identity',stem))
   require(set(md['held_people'])==set(held.person) and set(md['train_people'])==set(mapping[mapping.isin([i,j])].index) and not set(md['held_people'])&set(md['train_people']),('training/held identity',stem))
   require(md['presentations']==1200*96,('budget',stem))
   available=BASE+[a for a in NEW if a in md['new_arms']]
   require('R63' in available and 'R36' in available,('missing swap arm',stem))
   require(set(md['missing'])==set(ARMS)-set(available),('infeasible receipt mismatch',stem))
   hashes.append(dict(cell=stem,active_file=str(npz.relative_to(ROOT)).replace('\\','/'),runner_digest=codehash,pred_sha256=md['file_sha256'],design_sha256=md['design_sha256'],receipt_sha256=sha(receipt),schedule_ids_sha256=md['schedule_ids_sha256']))
   with np.load(design,allow_pickle=False) as f:
    M={x:f[x] for x in f.files if x!='pi'}; pi=f['pi']
   require(set(M)=={'R33','R66',*[x for x in NEW if x in available]},('design arity',stem))
   require(np.all(pi>0) and abs(pi.sum()-1)<1e-10,('weights',stem))
   for a,P in M.items():
    b=a[-1];target=M['R'+b+b];source=M['R'+a[1]+b] if a.startswith('E') else M['R'+a[1]*2]
    g=float(md['math'][a].get('gamma',1))
    require(np.array_equal(P.diagonal(),np.zeros(k)) and (P[dmask]>0).all(),('offdiagonal support',stem,a))
    d=np.log(P[dmask])-g*np.log(source[dmask])
    row_err=np.max(np.abs(P.sum(1)-1));margin_err=np.max(np.abs(pi@P-pi@target));log_err=np.max(np.abs(d-X@np.linalg.lstsq(X,d,rcond=None)[0]))
    max_math['row']=max(max_math['row'],row_err);max_math['margin']=max(max_math['margin'],margin_err);max_math['log']=max(max_math['log'],log_err)
    require(max(row_err,margin_err,log_err)<1e-8,('independent constraint failed',stem,a))
    if a.startswith('E'):
     err=abs(H(P,pi)-H(M['R6'+b],pi)); max_math['entropy']=max(max_math['entropy'],err)
     require(err<2e-9,('matched aggregate conditional entropy',stem,a))
   with np.load(npz,allow_pickle=False) as z:
    require(str(z['ds'].item())==ds and tuple(z['pair'])==(i,j) and int(z['v'].item())==v and int(z['seed'].item())==seed,('NPZ identity',stem))
    p=z['person'];y=z['y'];ii=z['window_index']
    np.testing.assert_array_equal(ii,idx);np.testing.assert_array_equal(p,held.person);np.testing.assert_array_equal(y,held.y)
    require(set(z.files)==set(available)|{'ds','pair','v','seed','person','y','window_index'},('unexpected logits names',stem))
    Z={a:z[a] for a in available}
   for a,L in Z.items():require(L.shape==(len(y),k) and np.isfinite(L).all(),('logit invalid',stem,a))
   # Native frozen historical *inner source* anchor, only the 4 permitted cases.
   anchor_exact={}
   for a,b in zip(BASE,['LS','KD','Prior3','Prior6']):
    path=VAL/f'runs/performance/inner/{ds}/T{i}{j}_V{v}_m1_s{seed}_w1_n1200_{b}v0100.npz'
    require(sha(path)==md['hist_file_sha256'][a],('historic source anchor hash',stem,a))
    with np.load(path,allow_pickle=False) as ref:
     np.testing.assert_array_equal(ref['person'],p);np.testing.assert_array_equal(ref['y'],y)
     anchor_exact[a]=np.array_equal(ref['z'],Z[a])
     if md['controls_reused'][a]:require(anchor_exact[a],('reused anchor not identical',stem,a))
     if a=='Prior6':
      require(anchor_exact[a]==md['prior6_replay_bitwise'] and np.isclose(float(np.max(np.abs(ref['z']-Z[a]))),md['prior6_replay_absmax'],atol=1e-12,rtol=0),('anchor replay discrepancy',stem))
   exact_cells+=int(md['prior6_replay_bitwise']);reuse_count+=sum(md['controls_reused'].values());fit_count+=len(available)-sum(md['controls_reused'].values())
   covers.append(dict(ds=ds,implementation='MOT_native_layout_correction' if ds=='MOT' else 'original',pair=f'T{i}{j}',v=v,seed=seed,people=len(np.unique(p)),windows=len(y),new_arms=' '.join(a for a in NEW if a in available),infeasible=' '.join(md['missing']),endpoint_exact=md['prior6_replay_bitwise'],endpoint_absmax=md['prior6_replay_absmax'],controls_reused=sum(md['controls_reused'].values()),entropy_brackets=json.dumps(md['missing']),gamma33=md['math']['E33'].get('gamma'),gamma36=md['math']['E36'].get('gamma')))
   for who in np.unique(p):
    m=p==who;truth=y[m].astype(int);require(set(truth)==set(range(k)),('missing native class',stem,who))
    loc={};common=dict(ds=ds,pair=f'T{i}{j}',v=v,seed=seed,person=who,n=len(truth))
    W=one[truth]
    for a,L0 in Z.items():
     L=L0[m].astype('float64'); lp=L-logsumexp(L,axis=1,keepdims=True);pr=lp.argmax(1);N=-lp[np.arange(len(L)),truth];cm=np.bincount(k*truth+pr,minlength=k*k).reshape(k,k)
     perclass=200*np.diag(cm)/(cm.sum(0)+cm.sum(1))
     score=dict(F1=perclass.mean(),acc=100*np.mean(pr==truth),NLL=N.mean(),Brier=np.square(np.exp(lp)-W).sum(1).mean())
     f1_error=max(f1_error,abs(score['F1']-100*f1_score(truth,pr,labels=np.arange(k),average='macro')))
     levels.append(dict(**common,arm=a,**score))
     loc[a]=(pr,N,score)
    for a in available:
     for b in BASE:
      if a==b:continue
      pr,N,sa=loc[a]; rb,R,sb=loc[b]; A=pr==truth; B=rb==truth
      d=dict(**common,arm=a,baseline=b,**{x:sa[x]-sb[x] for x in sa})
      d.update(A_F1=sa['F1'],B_F1=sb['F1'],A_NLL=sa['NLL'],B_NLL=sb['NLL'],fix=100*np.mean(A&~B),damage=100*np.mean(B&~A),NLL_same_top1=np.mean((N-R)*(pr==rb)),NLL_changed_top1=np.mean((N-R)*(pr!=rb)))
      ixW=(truth==walks);ixS=np.isin(truth,stairs)
      d.update(walk_to_stairs=100*np.mean(ixW*(np.isin(pr,stairs).astype(int)-np.isin(rb,stairs).astype(int))),stairs_to_walk=100*np.mean(ixS*((pr==walks).astype(int)-(rb==walks).astype(int))),sit_to_stand=100*np.mean((truth==sit)*((pr==stand).astype(int)-(rb==stand).astype(int))),stand_to_sit=100*np.mean((truth==stand)*((pr==sit).astype(int)-(rb==sit).astype(int))))
      require(abs(d['acc']-d['fix']+d['damage'])<1e-10 and abs(d['NLL']-d['NLL_same_top1']-d['NLL_changed_top1'])<1e-10,('additive accuracy/NLL',stem))
      pairs.append(d)
    if 'E33' in available and 'E36' in available:
     for metric in ['F1','NLL','acc','Brier']:
      z={a:loc[a][2][metric] for a in available}
      assoc=.5*(z['R63']-z['E33']+z['Prior6']-z['E36']);conc=.5*(z['E33']-z['Prior3']+z['E36']-z['R36']);margin=.5*(z['R36']-z['Prior3']+z['Prior6']-z['R63']);total=z['Prior6']-z['Prior3']
      require(abs(assoc+conc+margin-total)<1e-11,('three-factor decomposition',stem))
      parts.append(dict(**common,metric=metric,association=assoc,concentration=conc,recipient_margin=margin,total=total))
L=pd.DataFrame(levels);C=pd.DataFrame(pairs);D=pd.DataFrame(parts);V=pd.DataFrame(covers)
require(nwin==28631 and L[['ds','person']].drop_duplicates().shape[0]==83,'frozen 83-person / 28,631 source window population changed')
require(not L.duplicated(['ds','person','seed','arm']).any() and not C.duplicated(['ds','person','seed','arm','baseline']).any(),'duplicate person-seed')
require(f1_error<1e-10,'sklearn independent macro-F1 check')
def agg(g,cols,ci=False):
 out=[]
 for ds in ORDER:
  sub=g if ds=='equal' else g[g.ds==ds]
  if sub.empty:continue
  by_person=sub.groupby(['ds','person'],as_index=False)[cols].mean()
  by_ds=by_person.groupby('ds')[cols].mean()
  # Missing entire libraries must not contribute to a four-library mean.
  if ds=='equal' and set(by_ds.index)!=set(DS):continue
  # The bootstrap treats people as units within library, not windows or seeds.
  point=by_ds.mean(0);line=dict(ds=ds,people=len(by_person),person_seed=len(sub),cells=sub[['ds','v','seed']].drop_duplicates().shape[0],windows=int(sub.n.sum()),**point.to_dict())
  if ci:
   rng=np.random.default_rng(20261230)
   B=[]
   for _,t in by_person.groupby('ds'):
    x=t[cols].to_numpy(float);n=len(x);w=rng.multinomial(n,np.repeat(1/n,n),size=12000)/n;B.append(w@x)
   lo,hi=np.quantile(np.mean(B,axis=0),[.025,.975],axis=0)
   for col in ['F1','NLL','acc']:
    q=cols.index(col);line[col+'_lo']=float(lo[q]);line[col+'_hi']=float(hi[q])
   line['positive_F1_people']=int((by_person.F1>0).sum())
   line['positive_F1_seeds']=int((sub.groupby(['ds','seed']).F1.mean().groupby('seed').mean()>0).sum())
  out.append(line)
 return out
level_rows=[]
for a,g in L.groupby('arm'):
 for item in agg(g,['F1','acc','NLL','Brier']):level_rows.append(dict(arm=a,**item))
level_table=pd.DataFrame(level_rows)
pair_rows=[]
for (a,b),g in C.groupby(['arm','baseline']):
 cols=['A_F1','B_F1','A_NLL','B_NLL','F1','NLL','acc','Brier','fix','damage','NLL_same_top1','NLL_changed_top1','walk_to_stairs','stairs_to_walk','sit_to_stand','stand_to_sit']
 for item in agg(g,cols,True):pair_rows.append(dict(arm=a,baseline=b,**item))
pair_table=pd.DataFrame(pair_rows)
for table in [level_table,pair_table]:
 table['complete_scope']=table.cells.eq(np.where(table.ds.eq('equal'),24,6))
dec_rows=[]
if len(D):
 for metric,g in D.groupby('metric'):
  for item in agg(g,['association','concentration','recipient_margin','total']):dec_rows.append(dict(metric=metric,**item))
decomp=pd.DataFrame(dec_rows)
print('COVERAGE', V.groupby('ds')[['people','windows','controls_reused','endpoint_exact']].sum().to_dict(),len(V),exact_cells,fit_count,reuse_count,nwin,'math',max_math,'sklearn',f1_error)
print(level_table[level_table.ds.eq('equal')][['arm','F1','NLL','people','cells']].round(4).to_string(index=False))
print(pair_table[(pair_table.baseline=='Prior6')][['arm','ds','F1','F1_lo','F1_hi','NLL','fix','damage','cells']].round(4).to_string(index=False))
print('DECOMPOSITION',decomp.to_string(index=False))
# Write only after complete predeclared seed matrix & independent validations pass.
OUT.mkdir(exist_ok=True)
for name,table in [('levels.csv',level_table),('paired_deltas.csv',pair_table),('decomposition_common_feasible.csv',decomp),('coverage.csv',V)]:table.to_csv(OUT/name,index=False,encoding='utf-8-sig')
audit=dict(code_digests=codehashes,MOT_layout_receipt_sha256=sha(CORR/'source_native_layout.json'),MOT_layout_receipt=layout,excluded_invalid_original_MOT_cells=sorted(s for s in expected if s.startswith('MOT_')),remaining_original_MOT_shard_names=sorted(x.name for x in (ROOT/'shards').glob('MOT_*.npz')),expected=len(expected),receipts=len(V),source_unique_windows=nwin,source_unique_people=L[['ds','person']].drop_duplicates().shape[0],output_logits=sum(len(x.split())+len(BASE) for x in V.new_arms),actual_training_fits=fit_count,exact_prior6_replay_cells=exact_cells,reused_control_outputs=reuse_count,independent_sklearn_f1_max_error=f1_error,independent_max_math_error=max_math,files=hashes,limits='No held h0 labels/logits loaded. Fixed 2 x 3 source lanes; fixed LowKD10 not independent tuned optimum. E averages involve their available cells; compare paired_delta A_F1/B_F1 only on the same cells. Three-component identity uses cells with both E variants. No temperature calibration; windows not independent, descriptive person bootstrap only.')
(OUT/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
# Two-panel figure: absolute scores and matched baseline differences.

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
def grid(table,value):
 return table.pivot(index='arm',columns='ds',values=value).reindex(index=ARMS,columns=ORDER).to_numpy(float)
A=grid(level_table,'F1')
B=grid(pair_table[pair_table.baseline=='Prior6'],'F1')
B[ARMS.index('Prior6')]=0
# Mask any incomplete E cell, so the main panels never compare unlike coverage.
coverage=grid(level_table,'cells')
target_cells=np.array([6,6,6,6,24])
missing=coverage!=target_cells[None,:];A[missing]=np.nan;B[missing]=np.nan
fig,axes=plt.subplots(1,2,figsize=(13.5,7.0),layout='constrained')
fig.suptitle('四库源端先导｜6.8K 学生，1200 步，2 颗配对种子',fontsize=19,weight='bold')
maxabs=max(.3,float(np.nanmax(np.abs(B))))
for ax,a,title,cmap,norm,fmt in [(axes[0],A,'逐人宏 F1（%）','YlGnBu',None,'{:.2f}'),(axes[1],B,'相对 Prior6 的 F1 差值（百分点）','RdYlGn',TwoSlopeNorm(vmin=-maxabs,vcenter=0,vmax=maxabs),'{:+.2f}')]:
 im=ax.imshow(a,cmap=cmap,norm=norm,aspect='auto')
 ax.set_title(title,pad=12);ax.set_xticks(range(5),['AICOS','KU','MotionSense','WISDM','四库等权'],rotation=30,ha='right')
 ax.set_yticks(range(8),ARMS)
 for i in range(8):
  for j in range(5):
   v=a[i,j]; color='white' if np.isfinite(v) and (cmap=='YlGnBu' and im.norm(v)>.62 or cmap=='RdYlGn' and abs(v)>.78*maxabs) else '#232323'
   ax.text(j,i,fmt.format(v) if np.isfinite(v) else '不完整',ha='center',va='center',color=color,fontsize=10,weight='bold' if j==4 else 'normal')
 ax.axvline(3.5,color='#303030',linewidth=1.4);fig.colorbar(im,ax=ax,shrink=.68,pad=.03)
fig.supxlabel('固定 LS10 与 LowKD10（未独立选参）；仅展示完整匹配格。熵匹配不可行则留空；未使用 h=0 或外验。',fontsize=10)
fig.savefig(OUT/'IPF_四库源端_F1对照.png',dpi=180,bbox_inches='tight');plt.close(fig)
print('ARTIFACTS',OUT)
