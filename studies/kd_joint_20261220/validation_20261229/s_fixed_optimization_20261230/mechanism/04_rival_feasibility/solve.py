"""Source-only target-level feasibility; read actual 6-axis weighted class priors, no student/student logits/outer labels. scipy SLSQP; repeatable finite solver, not impossibility proof."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[v]='1'
from pathlib import Path
import csv,itertools,json,hashlib,time
import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy
import warnings
warnings.filterwarnings("ignore",message="Values in x were outside bounds")
OUT=Path(__file__).resolve().parent
KROOT=OUT.parent/'cross_field_pilot_20261230'/'ipf'
def H(q): return -xlogy(q,q).sum(1)
def solve(P,pi,idx):
    n=len(pi); a=np.arange(n); peak=P.max(1); old=P.argmax(1); ent=H(P)
    cs=pi@P
    rng=np.random.default_rng(98731+idx)
    # Fixed allowable branch priorities: intact lead and alternate leading rivals. Never inspect student performance.
    raw=[]
    for i in range(n):
        for q in range(n):
            if q not in (i,old[i]):
                b=old.copy(); b[i]=q; raw.append(b)
    for i,j in itertools.combinations(range(n),2):
        if old[i]!=old[j] and old[j]!=i and old[i]!=j:
            b=old.copy(); b[i],b[j]=old[j],old[i]; raw.append(b)
    # Greedy feasibility prioritization purely on target margins. Add multirow branches.
    for l in range(30):
        b=np.array([rng.choice(np.flatnonzero(a!=i)) for i in a]);raw.append(b)
    def score(b):
        base=np.zeros_like(P);base[a,b]=peak
        cap=np.tile(peak[:,None],(1,n));cap[a,a]=0
        return float((np.maximum(pi@base-cs,0.)+np.maximum(cs-pi@cap,0.)).sum()),-float(pi@(b!=old))
    raw={tuple(b):b for b in raw}
    branches=[old]+[b for b in sorted(raw.values(),key=score) if score(b)[0]<1e-11][:22]
    rec=[]; bestP={}
    for ib,b in enumerate(branches):
        mask=(~np.eye(n,dtype=bool));mask[a,b]=False
        ii,jj=np.where(mask); const=np.zeros_like(P);const[a,b]=peak
        hi=(peak[:,None]*np.ones((1,n)))[ii,jj]-1e-10;lo=np.repeat(1e-12,len(ii));bounds=list(zip(lo,hi))
        R=np.eye(n)[ii].T; C=np.eye(n)[jj].T*pi[ii];c0=pi@const
        def pack(x):
            Q=const.copy();Q[ii,jj]=x;return Q
        def eq(x):
            return np.r_[R@x+peak-1,H(pack(x))-ent, (C@x+c0-cs)[:-1]]
        def jac(x):return np.vstack((R,R*(-np.log(x)-1),C[:-1]))
        weight=pi[ii]; ref=P[ii,jj]
        def obj(x):return -np.dot(weight,(x-ref)**2)
        def jacobj(x): return -2*weight*(x-ref)
        # Start from an exact row permutation; preserve each row's H, max and shape, columns not yet locked.
        Q=P.copy()
        Q[a,b],Q[a,old]=P[a,old],P[a,b]
        # Starting from identity is stationary for TV-maximization: perturb lower-rank values.
        for i in a:
            others=np.flatnonzero(mask[i]); Q[i,others]=rng.permutation(Q[i,others])
        x0=np.clip(Q[ii,jj],lo,hi)
        res=minimize(obj,x0,method='SLSQP',jac=jacobj,bounds=bounds,constraints=[dict(type='eq',fun=eq,jac=jac)],options=dict(maxiter=150,ftol=2e-12,disp=False))
        T=pack(res.x);rown=np.max(abs(T.sum(1)-1));col=np.max(abs(pi@T-cs));he=np.max(abs(H(T)-ent));ma=np.max(abs(T.max(1)-peak)); num=np.max([rown,col,he,ma]);ok=num<1e-8 and T.min()>=0
        tv=float(pi@(.5*abs(T-P).sum(1))); diff=float(pi@(T.argmax(1)!=old)); min_gap=float(np.min(np.sort(T,axis=1)[:,-1]-np.sort(T,axis=1)[:,-2]))
        # Treat a nearly tied maximum as non-actionable rival change. Require 1% of wrong-class mass gap.
        gap=np.sort(T,axis=1)[:,-1]-np.sort(T,axis=1)[:,-2]; gap0=np.sort(P,axis=1)[:,-1]-np.sort(P,axis=1)[:,-2]
        robust=float(pi@((T.argmax(1)!=old)&(gap>=.01)&(gap0>=.01)))
        rr=dict(branch=ib,solve_success=bool(res.success),max_row_err=rown,max_col_err=col,max_entropy_err=he,max_peak_err=ma,conditional_weighted_TV=tv,changed_top_mass=diff,robust_changed_top_mass=robust,min_gap=min_gap,feasible=bool(ok),passes=bool(ok and tv>=.05 and robust>=.1))
        rec.append(rr)
        if ok: bestP[ib]=T
    good=[x for x in rec if x['feasible']]
    best=max(good,key=lambda x:(x['passes'],x['robust_changed_top_mass'],x['conditional_weighted_TV'])) if good else None
    return rec,best,(bestP[best['branch']] if best is not None else None)
def main():
    source=[*sorted((KROOT/'designs').glob('*.npz'))];source=[p for p in source if not p.name.startswith('MOT')]+list(sorted((KROOT/'corrections'/'MOT_native_layout'/'designs').glob('*.npz')));assert len(source)==24,len(source)
    allr=[];summary=[];mats={};prov=[]
    for ix,p in enumerate(sorted(source,key=lambda f:f.name)):
        with np.load(p) as z:pi=z['pi'].astype(float);P=z['R66'].astype(float)
        assert np.max(abs(P.sum(1)-1))<1e-9 and abs(pi.sum()-1)<1e-9 and np.all(P.diagonal()==0)
        rec,best,T=solve(P,pi,ix);allr.extend([dict(cell=p.stem,**r) for r in rec]); key=p.stem
        summary.append(dict(cell=key,n_branches=len(rec),feasible=sum(r['feasible'] for r in rec),passes=sum(r['passes'] for r in rec),best_branch=None if not best else best['branch'],conditional_TV=None if not best else best['conditional_weighted_TV'],robust_changed_top_mass=None if not best else best['robust_changed_top_mass']))
        if T is not None:mats[key]=T
        prov.append(dict(cell=key,source=str(p.relative_to(KROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        print(key,summary[-1],flush=True)
    for name,rows in [('feasibility_by_branch.csv',allr),('feasibility_by_cell.csv',summary),('sources.csv',prov)]:
        with (OUT/name).open('x',encoding='utf-8',newline='') as f: wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    with (OUT/'best_candidates.npz').open('xb') as f:np.savez_compressed(f,**mats)
if __name__=='__main__':main()
