"""Construct TWO matched controls, not an exact placebo for the original teacher.
No argument: previous MOT/UCI priors; argument: folder containing designs/ and (if present) corrections/MOT_native_layout/designs/.
Use e.g. --out local_mirror. Output includes negative cases, pi and candidate matrices, never windows.
"""
from pathlib import Path
import argparse,os,sys,itertools
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.special import entr

def tv(P,Q,p): return .5*p@np.abs(P-Q).sum(axis=1)
def fit(R,p):
    K=len(p); n=K*K; assert p.min()>0 and abs(p.sum()-1)<1e-8 and R.shape==(K,K)
    assert np.max(abs(R.sum(1)-1))<1e-8 and np.max(abs(R.diagonal()))<1e-8 and R.min()>=0
    E=np.eye(n).reshape(K,K,n)
    eq=[*E.sum(1),*np.einsum('i,ijk->jk',p,E)]
    rhs=[*np.ones(K),*(p@R)]
    mat=np.eye(n)
    cost=np.r_[np.zeros(n),np.repeat(p,K)*.5]
    delta=.01251
    best=None; tested=0
    for i,j,a,b in itertools.permutations(range(K),4):
        if p[i]<.1 or R[i].argmax()!=a or R[i,a]-R[i,b]<.01 or R[j,b]<=R[j,a]:continue
        tested+=1
        def pad(v):return np.c_[v,np.zeros_like(v)]
        pairs=pad(np.array([*eq,E[i,a]-E[i,b],E[j,a]-E[j,b]]))
        others=pad(np.array([E[i,k]-E[i,a] for k in range(K) if k not in [a,b]]))
        bounds=[(0,0) if k==l else (1e-7,1.) for k in range(K) for l in range(K)]+[(0,None)]*n
        for k in (i,j):bounds[k*K+a]=(delta/p[k]+1e-6,1.)
        res=linprog(cost,np.vstack((np.c_[mat,-mat],np.c_[-mat,-mat],others)),np.r_[R.ravel(),-R.ravel(),np.full(K-2,delta/p[i]-.01001)],
            pairs,np.r_[rhs,0.,0.],bounds=bounds,method='highs',options={'primal_feasibility_tolerance':1e-9})
        if not res.success:continue
        C=res.x[:n].reshape(K,K)
        D=delta*(E[i,a]/p[i]-E[i,b]/p[i]-E[j,a]/p[j]+E[j,b]/p[j]).reshape(K,K)
        P,Q=C+D,C-D
        err=max([abs(X.sum(1)-1).max() for X in [P,Q]]+[abs(p@(X-R)).max() for X in [P,Q]]+
                [abs(np.sort(P)-np.sort(Q)).max(),abs(entr(P).sum(1)-entr(Q).sum(1)).max(),abs(P.max(1)-Q.max(1)).max()])
        ok=lambda X:np.sort(X)[:,-1]-np.sort(X)[:,-2]>=.01
        change=p@((P.argmax(1)!=Q.argmax(1))&ok(P)&ok(Q))
        assert err<1e-8 and min(P.min(),Q.min())>=-1e-10 and change>=.10 and tv(P,Q,p)>=.05
        dist=lambda A:p@((A-R)**2).sum(1)
        assert dist(P)<dist(Q)
        entry=dict(i=i,j=j,a=a,b=b,midTV=tv(C,R,p),plusTV=tv(P,R,p),minusTV=tv(Q,R,p),
                   switched=change,error=err,contrastTV=tv(P,Q,p),squared_preference=dist(Q)-dist(P))
        key=entry['midTV'],entry['plusTV']+entry['minusTV'],i,j,a,b
        if best is None or key<best[0]:best=(key,entry,P,Q)
    if best is None:return dict(tested=tested,feasible=False),{}
    _,entry,P,Q=best
    return dict(tested=tested,feasible=True,**entry),dict(plus=P,minus=Q,pi=p)
def past():
    root=Path(os.environ.get('HAR_PRIOR','source')).resolve()
    sys.path.insert(0,str(root/'code'))
    from inputs_edge import dataset,STEPS,BATCH
    for ds in ['MOT','UCI']:
        d,*_=dataset(ds)
        for h in range(4):
            t=d[d.fold!=h];g=t.groupby(['person','y']).ngroup().values
            for seed in range(31501,31507):
                n=BATCH*STEPS;rng=np.random.default_rng([seed,h,int(ds=='UCI')])
                ix=np.concatenate([rng.permutation(len(t)) for _ in range((n+len(t)-1)//len(t))])[:n]
                w=(1/np.bincount(g)[g])[ix]
                pi=np.bincount(t.y.values[ix],weights=w);pi/=pi.sum()
                folder=root/'results' if seed<=31502 else root/'results/repeat'
                stem=f'{ds}_{h}_{seed}'
                with np.load(folder/'design'/(stem+'.npz')) as z:
                    for a in ['rho3','rho6']:
                        if a in z:yield ds,stem+'_'+a,a,z[a],pi
def local(src):
    base=src/'designs' if (src/'designs').exists() else src
    paths={p.stem:p for p in base.glob('*.npz')}
    paths.update({p.stem:p for p in (src/'corrections/MOT_native_layout/designs').glob('MOT*.npz')})
    assert paths
    for name,f in sorted(paths.items()):
        with np.load(f) as z:yield name.split('_')[0],name,'R66',z['R66'].astype(float),z['pi'].astype(float).ravel()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('src',type=Path,nargs='?');ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    out=args.out or Path(__file__).resolve().parent/('mirror_local' if args.src else 'mirror')
    out.mkdir(parents=True,exist_ok=True)
    rows=[];mats={}
    for ds,name,axis,R,p in (local(args.src) if args.src else past()):
        row,z=fit(R,p)
        rows.append(dict(ds=ds,cell=name,axis=axis,**row))
        mats.update({name+'_'+k:v for k,v in z.items()})
    t=pd.DataFrame(rows)
    t.to_csv(out/'audit.csv',index=False)
    np.savez_compressed(out/'candidates.npz',**mats)
    print(t.groupby(['ds','axis']).feasible.agg(['sum','size']))
    if mats:print(t[['midTV','plusTV','minusTV','error','switched','contrastTV']].agg(['min','median','max']))
