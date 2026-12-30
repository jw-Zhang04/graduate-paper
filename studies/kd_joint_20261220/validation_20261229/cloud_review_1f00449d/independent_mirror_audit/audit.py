from pathlib import Path
import csv, hashlib, sys, json
import numpy as np, itertools, scipy.optimize as so
from scipy.special import xlogy
b=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'cross_field_pilot_20261230'/'ipf'
paths={p.stem:p for p in (b/'designs').glob('*.npz')};paths.update({p.stem:p for p in (b/'corrections/MOT_native_layout/designs').glob('*.npz')})
assert len(paths)==24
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

out=Path(__file__).resolve().parent
fields=['center_tv','sum_pm_tv','quadruple','error','reliable_top_switch_weight','contrast_tv','weighted_square_preference','original_row_entropy_maxdiff_nats','original_row_peak_maxdiff','plus_original_tv','minus_original_tv']
def summary(x):
 return dict(zip(fields,x)) if x else {k:None for k in fields}
rows=[]; commonrows=[]
for name,path in sorted(paths.items()):
 src_sha=hashlib.sha256(path.read_bytes()).hexdigest()
 with np.load(path,allow_pickle=False) as z:
  pi=z['pi'].astype(float)
  g={arm:solve(z[arm].astype(float),pi) for arm in ['R33','R66']}
  for arm,x in g.items():
   rows.append(dict(cell=name,axis=arm,source=str(path.relative_to(b)),source_sha256=src_sha,feasible_count=len(x),feasible=bool(x),**summary(x[0] if x else None)))
  a,both=({x[2]:x for x in g[arm]} for arm in ['R33','R66'])
  common=set(a)&set(both)
  q=min(common,key=lambda k:(max(a[k][0],both[k][0]),a[k][0]+both[k][0],k)) if common else None
  commonrows.append(dict(cell=name,source=str(path.relative_to(b)),source_sha256=src_sha,common_feasible=bool(common),common_count=len(common),common_quadruple=q,
    both_center_tv_le_005=(max(a[q][0],both[q][0])<=.05) if q else False,
    **{arm+'_'+key:val for arm,d in [('R33',a),('R66',both)] for key,val in summary(d[q] if q else None).items()}))
for name,records in [('axis_independent_cells.csv',rows),('same_quadruple_cells.csv',commonrows)]:
 p=out/name
 with p.open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 print(name,len(records),hashlib.sha256(p.read_bytes()).hexdigest())
print('axis solved',sum(r['feasible'] for r in rows),'of',len(rows),'common solved',sum(r['common_feasible'] for r in commonrows),'of',len(commonrows),'center distance <=.05 rows',sum(r['both_center_tv_le_005'] for r in commonrows))
