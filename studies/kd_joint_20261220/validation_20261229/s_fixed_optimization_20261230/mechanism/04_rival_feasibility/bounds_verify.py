"""Post-search diagnostic only; no new candidates or retraining. Enumerate all possible per-row top wrong-class identities; exclude only those violating necessary entropy-bound cut inequalities."""
import itertools,csv,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import xlogy
D=Path(__file__).resolve().parent
def ent(v):return -xlogy(v,v).sum(-1)
def cut(n,k,h):
 if k==0:return 0.,0.
 if k==n:return 1.,1.
 def f(u):return -xlogy(u,u/k)-xlogy(1-u,(1-u)/(n-k))-h
 opt=k/n
 assert f(opt)>-1.e-8
 if f(opt)<=1e-12:return opt-1e-5,opt+1e-5
 return (0. if f(0.)>=0 else max(0,brentq(f,0,opt)-1e-9)),(1. if f(1.)>=0 else min(1,brentq(f,opt,1)+1e-9))
def bounds(P,pi):
 k=len(pi);a=np.arange(k);b=P.max(1);r0=P.argmax(1);s=1-b;hr=np.array([ent(np.delete(np.delete(P[i],r0[i]),i-(i>r0[i]))/s[i]) for i in a])
 c=pi@P
 choices=np.array(list(itertools.product(*[a[a!=i] for i in a])))
 valid=np.ones(len(choices),bool)
 for mask in range(1,2**k-1):
  T=(mask&(1<<a))>0;lo=np.zeros_like(P);hi=np.zeros_like(P)
  for i in a:
   for j in a[a!=i]:
    cols=(a!=i)&(a!=j);nn=sum(cols&T);d=k-2
    l,h=cut(d,nn,hr[i]);mn=max(l*s[i],s[i]-(d-nn)*b[i],0.);mx=min(h*s[i],nn*b[i],s[i])
    lo[i,j]=pi[i]*(mn+b[i]*T[j]);hi[i,j]=pi[i]*(mx+b[i]*T[j])
  valid &= (lo[a,choices].sum(1)<=c[T].sum()+1e-8)&(hi[a,choices].sum(1)>=c[T].sum()-1e-8)
 assert np.any(np.all(choices[valid]==r0,axis=1))
 gap=np.sort(P,axis=1)[:,-1]-np.sort(P,axis=1)[:,-2];rob=((choices!=r0)&(gap>=.01))@pi
 return dict(all_top_patterns=len(choices),not_excluded=int(sum(valid)),max_possible_robust_changed_top_mass_upper=float(rob[valid].max()),patterns_meeting_10pct_not_excluded=int(sum(valid&(rob>=.10))))
src=list(csv.DictReader((D/'sources.csv').open()));summ={r['cell']:r for r in csv.DictReader((D/'feasibility_by_cell.csv').open())}
v={};out=[]
with np.load(D/'best_candidates.npz') as m:
 for r in src:
  p=D.parent/'cross_field_pilot_20261230/ipf'/r['source'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
  with np.load(p) as z:P=z['R66'];pi=z['pi']
  s=summ[r['cell']];bb=bounds(P,pi);out.append(dict(cell=r['cell'],**bb))
  if r['cell'] not in m:continue
  Q=m[r['cell']];k=len(pi);assert (Q>=0).all() and (Q.diagonal()==0).all()
  tests=np.array([abs(Q.sum(1)-1).max(),abs(pi@Q-pi@P).max(),abs(ent(Q)-ent(P)).max(),abs(Q.max(1)-P.max(1)).max()]);assert (tests<1e-8).all()
  TV=pi@(.5*abs(Q-P).sum(1));gaps=lambda A:np.sort(A,axis=1)[:,-1]-np.sort(A,axis=1)[:,-2];rc=pi@((P.argmax(1)!=Q.argmax(1))&(gaps(P)>=.01)&(gaps(Q)>=.01));assert abs(TV-float(s['conditional_TV']))<1e-10 and rc<=bb['max_possible_robust_changed_top_mass_upper']+1e-8
  v[r['cell']]=dict(max_errors=tests.tolist(),TV=TV,robust_mass=rc)
with (D/'bounds_by_cell.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
import json
(D/'verification.json').write_text(json.dumps(v,indent=2))
