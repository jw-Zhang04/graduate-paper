from zipfile import ZipFile
from io import BytesIO
from pathlib import Path
import sys,hashlib
import numpy as np, pandas as pd, itertools, scipy.optimize as so, scipy.stats as ss
from scipy.special import xlogy
def solve(R,p):
 K=len(p); n=K*K; delta=.01251;eye=np.eye(n);E=eye.reshape(K,K,n)
 assert np.abs(p.sum()-1)<1e-8 and p.min()>0 and np.allclose(R.sum(1),1,atol=1e-8,rtol=0) and np.allclose(R.diagonal(),0,atol=1e-8,rtol=0) and R.min()>=0
 Aeq=np.vstack([E.sum(1),np.einsum('i,ijk->jk',p,E)])
 beq=np.r_[np.ones(K),p@R]
 W=np.repeat(p,K)
 tv=lambda X,Y:.5*np.dot(W,np.abs(X-Y).ravel())
 h=lambda X:-xlogy(X,X).sum(1)
 cand=[]
 for i,j,a,c in itertools.permutations(range(K),4):
  if p[i]<.1 or R[i].argmax()!=a or R[i,a]-R[i,c]<.01 or R[j,c]<=R[j,a]:continue
  D=delta*(E[i,a]-E[i,c])/p[i]-delta*(E[j,a]-E[j,c])/p[j];D=D.reshape(K,K)
  eql=np.vstack([Aeq,E[i,a]-E[i,c],E[j,a]-E[j,c]])
  ae=np.hstack([eql,np.zeros_like(eql)])
  dis=np.stack([E[i,k]-E[i,a] for k in range(K) if k not in [a,c]])
  au=np.vstack([np.hstack([eye,-eye]),np.hstack([-eye,-eye]),np.hstack([dis,np.zeros_like(dis)])])
  bu=np.r_[R.ravel(),-R.ravel(),np.repeat(delta/p[i]-.01001,len(dis))]
  bounds=[(0,0) if r==s else (max(abs(D[r,s])+1e-6,1e-7),1) for r in range(K) for s in range(K)]+[(0,None)]*n
  sol=so.linprog(np.r_[np.zeros(n),W*.5],A_ub=au,b_ub=bu,A_eq=ae,b_eq=np.r_[beq,0,0],bounds=bounds,method='highs',options={'primal_feasibility_tolerance':1e-9})
  if not sol.success:continue
  C=sol.x[:n].reshape(K,K);P=C+D;Q=C-D
  err=max(np.abs(P.sum(1)-1).max(),np.abs(Q.sum(1)-1).max(),np.abs(P.diagonal()).max(),np.abs(Q.diagonal()).max(),np.abs(p@P-p@R).max(),np.abs(p@Q-p@R).max(),np.abs(np.sort(P)-np.sort(Q)).max(),np.abs(h(P)-h(Q)).max(),np.abs(P.max(1)-Q.max(1)).max())
  reliable=lambda X:(np.sort(X)[:,-1]-np.sort(X)[:,-2])>=.01
  changed=p@((P.argmax(1)!=Q.argmax(1))&reliable(P)&reliable(Q))
  dist=lambda X:p@((X-R)**2).sum(1)
  pref=dist(Q)-dist(P)
  algebra=4*delta*((R[i,a]-R[i,c])+(R[j,c]-R[j,a]))
  assert err<1e-8 and min(P.min(),Q.min())>=-1e-10 and changed>=.1 and tv(P,Q)>=.05 and pref>0 and abs(pref-algebra)<1e-9
  cand.append((tv(C,R),tv(P,R)+tv(Q,R),(i,j,a,c),err,changed,tv(P,Q),pref,np.abs(h(P)-h(R)).max(),np.abs(P.max(1)-R.max(1)).max(),tv(P,R),tv(Q,R)))
 return sorted(cand)

b=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else Path(__file__).resolve().parents[3]
folds=pd.read_csv(b/'mechanism_20261222/projection/boundary/matched/folds.csv')
rec=[]; errors=[]; weights=[]
auc=lambda a,b: (ss.rankdata(np.r_[a,b])[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b))
archive=Path(sys.argv[1]) if len(sys.argv)>1 else Path(r'C:\Users\ASUS\Downloads\HAR_Intervention_1f00449d.zip')
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='50ee374b151d27acb4c17217932b5278b89b89742981a60242affeb76c08b6e8'
out=Path(__file__).resolve().parent
with ZipFile(archive) as z:
 designs=pd.read_csv(BytesIO(z.read('investigation/results/designs.csv')))
 for r in designs.itertuples():
  tag=f'{r.ds}_{r.h}';q=np.load(BytesIO(z.read('investigation/results/runs/'+tag+'.npz')),allow_pickle=False)
  R=q['P6']; P=q['Plus']; Q=q['Minus'];p=q['pi'];C=(P+Q)/2;D=(P-Q)/2
  i,j,a,b2=r.i,r.j,r.a,r.b;k=len(p);B=.1*(1-1/k);d=.01251
  tv=lambda X,Y:.5*p@np.abs(X-Y).sum(1)
  h=lambda X:-xlogy(X,X).sum(1)
  exact=np.zeros_like(R);exact[i,a]=d/p[i];exact[i,b2]=-d/p[i];exact[j,a]=-d/p[j];exact[j,b2]=d/p[j]
  err=max(np.abs(P.sum(1)-1).max(),np.abs(Q.sum(1)-1).max(),np.abs(P.diagonal()).max(),np.abs(Q.diagonal()).max(),np.abs(p@P-p@R).max(),np.abs(p@Q-p@R).max(),np.abs(np.sort(P)-np.sort(Q)).max(),np.abs(h(P)-h(Q)).max(),np.abs(P.max(1)-Q.max(1)).max(),np.abs(D-exact).max(),abs(tv(P,Q)-.05004),abs(tv(C,R)-r.midTV))
  assert min(P.min(),Q.min())>=0 and err<1e-8
  cand=solve(R,p);opt=cand[0]
  errors.append((tag,err,len(cand),tv(C,R)-opt[0],opt[2]==(i,j,a,b2),np.abs(h(P)-h(R)).max(),np.abs(P.max(1)-R.max(1)).max(),np.abs(D).max(),tv(C,R),tv(P,R),tv(Q,R),tv(P,Q),(i,j,a,b2),opt[2],r.switched,r.squared_preference,hashlib.sha256(z.read('investigation/results/runs/'+tag+'.npz')).hexdigest()))
  dset=pd.read_csv(b/'independent_20261222/results/train.csv' if r.ds=='AICOS' else b/'selection/results'/r.ds/'train.csv.gz')
  t=dset.iloc[q['train_idx']];u=dset.iloc[q['eval_idx']]
  assert np.array_equal(u.person.to_numpy(),q['subject']) and np.array_equal(u.y.to_numpy(),q['y'])
  m=folds[folds.ds==r.ds].set_index('person').fold
  assert (t.person.map(m)>0).all() and (t.person.map(m)!=r.h).all() and (u.person.map(m)==r.h).all() and not (set(t.person)&set(u.person))
  y=q['y'];subject=q['subject'];cells=t.groupby(['person','y']).ngroup().values
  for seed in [36101,36102]:
   rng=np.random.default_rng([seed,r.h]); n=450*48
   ii=np.concatenate([rng.permutation(len(t)) for _ in range(1+n//len(t))])[:n]
   gid=cells[ii];yy=t.y.to_numpy()[ii];wt=1/np.bincount(gid)[gid];wt*=450/wt.sum()
   pi_actual=np.bincount(yy,wt)/450
   pi32=np.bincount(yy,wt.astype('f'))/450
   batch_pi=np.stack([np.bincount(e,w,minlength=k)/w.sum() for e,w in zip(yy.reshape(-1,48),wt.reshape(-1,48))])
   weights.append((tag,seed,np.max(abs(pi_actual-p)),np.max(abs(pi32-p)),np.max(abs(batch_pi-p)),np.mean(np.max(abs(batch_pi-p),axis=1))))
   Z={arm:np.load(BytesIO(z.read(f'investigation/results/runs/{tag}_{seed}_{arm}.npz')),allow_pickle=False)['logits'].astype(float) for arm in ('P6','Plus','Minus')}
   for who in np.unique(subject):
    f=subject==who;U=f&(y==i);V=f&(y==j)
    h1={arm: (Z[arm][U,a]-Z[arm][U,b2]).mean()-(Z[arm][V,a]-Z[arm][V,b2]).mean() for arm in Z}
    A={arm:auc(Z[arm][U,a]-Z[arm][U,b2],Z[arm][V,a]-Z[arm][V,b2]) for arm in Z}
    T={arm:auc(Z[arm][U,i]-Z[arm][U,j],Z[arm][V,i]-Z[arm][V,j]) for arm in Z}
    ac={arm:np.mean(Z[arm][f].argmax(1)==y[f]) for arm in Z}
    rec.append(dict(ds=r.ds,h=r.h,seed=seed,person=who,Hpm=h1['Plus']-h1['Minus'],HplusP6=h1['Plus']-h1['P6'],HminusP6=h1['Minus']-h1['P6'],Apm=A['Plus']-A['Minus'],TP6=T['P6'],Tpm=T['Plus']-T['Minus'],Accpm=ac['Plus']-ac['Minus']))
 print('matrix audit tag/err/numfeasible/center-opt/quadmatch/maxHshift/maxPeakShift/maxD',errors)
 print('weights max',np.array([x[2:] for x in weights]).max(0))
 print('weights mean batch max',np.array([x[2:] for x in weights]).mean(0))
 df=pd.DataFrame(rec).groupby(['ds','h','person']).mean(numeric_only=True).reset_index()
 print('library mean',df.groupby('ds').mean(numeric_only=True).to_string())
 print('fold means',df.groupby(['ds','h']).mean(numeric_only=True).to_string())
 print('sign counts',df.assign(Pplus=df.HplusP6>0,Pminus=df.HminusP6<0,Hpos=df.Hpm>0).groupby('ds')[['Pplus','Pminus','Hpos']].sum().to_string())

 def save(name,df):
  f=out/name
  with f.open('x',encoding='utf-8',newline='') as h:df.to_csv(h,index=False)
  print(name,len(df),hashlib.sha256(f.read_bytes()).hexdigest())
 save('matrix_audit.csv',pd.DataFrame(errors,columns=['cell','max_abs_constraint_err','feasible_candidates','center_minus_opt_tv','quadmatch','max_entropy_shift_vs_original','max_peak_shift_vs_original','max_abs_D','center_tv','plus_tv','minus_tv','contrast_tv','cloud_quad','independent_quad','reported_switch_weight','reported_squared_preference','source_npz_sha256']))
 save('actual_pi_audit.csv',pd.DataFrame(weights,columns=['cell','seed','max_global_pi_err_f64','max_global_pi_err_f32','max_batch_pi_deviation','mean_batch_max_pi_deviation']))
 save('P6_anchor_person_seed.csv',pd.DataFrame(rec))
 save('P6_anchor_fold_mean.csv',df.groupby(['ds','h']).mean(numeric_only=True).reset_index().drop(columns=['person','seed']))
 save('P6_anchor_library_mean.csv',df.groupby('ds').mean(numeric_only=True).reset_index().drop(columns=['person','seed','h']))
