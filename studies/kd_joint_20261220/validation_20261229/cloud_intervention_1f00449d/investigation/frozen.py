"""Exploratory last-layer sufficiency. Frozen P3 representation, no test labels in the fit."""
from probe import *
from scipy.optimize import minimize
def fitted(X,wt,y,k,target,Z,l2=.001):
    # One L2 penalty for all coefficients, including intercept. No validation choice.
    mu=wt@X
    sd=np.sqrt(wt@((X-mu)**2))
    sd[sd<1.e-6]=1
    A=np.ascontiguousarray(np.c_[(X-mu)/sd,np.ones(len(X))])
    C=np.c_[(Z-mu)/sd,np.ones(len(Z))]
    b=target[y]
    def fg(w):
        W=w.reshape(-1,k)
        p=A@W
        p-=p.max(1,keepdims=True)
        exp=np.exp(p);tot=exp.sum(1)
        obj=wt@(np.log(tot)-(b*p).sum(1))+.5*l2*(w@w)
        grad=A.T@((exp/tot[:,None]-b)*wt[:,None])
        return obj,grad.ravel()+l2*w
    r=minimize(fg,np.zeros(A.shape[1]*k),jac=True,method='L-BFGS-B',options=dict(maxiter=400,gtol=1e-8,ftol=1e-13))
    norm=np.linalg.norm(r.jac)
    assert norm<1e-5
    return C@r.x.reshape(-1,k),r.fun,norm,r.nit
def collect_heads():
    path=OUT/'frozen';path.mkdir(exist_ok=True)
    for ds in FILES:
        t,x=get(ds);k=t.y.nunique();B=.1*(1-1/k)
        raw=torch.tensor(x[:,:,:3]).transpose(1,2).contiguous()
        raw/=raw.square().mean((1,2),keepdim=True).sqrt()
        for h in [1,2,3]:
            s=f'{ds}_{h}';ev=t.fold.values==h
            if not (runs/(s+'.npz')).exists():continue
            r=np.load(runs/(s+'.npz'))
            assert np.array_equal(t.row.values[ev],r['eval_idx'])
            tr=t[~ev];g=tr.groupby(['person','y']).ngroup().values
            wt=1/np.bincount(g)[g];wt/=wt.sum()
            for seed in seeds:
                dst=path/(s+f'_{seed}.npz');src=runs/(s+f'_{seed}_P3')
                if dst.exists() or not src.with_suffix('.pt').exists():continue
                z=np.load(src.with_suffix('.npz'))['logits']
                X=features(src.with_suffix('.pt'),k,raw,ev,z)
                pack={}
                for arm in ['Plus','Minus']:
                    q=(1-B)*np.eye(k)+B*r[arm]
                    pred,fun,norm,nit=fitted(X[~ev],wt,tr.y.values,k,q,X[ev])
                    pack[arm]=pred;pack[arm+'_meta']=np.array([fun,norm,nit])
                np.savez_compressed(dst,**pack)
                print('fit',s,seed,flush=True)
def scores():
    rows=[];aud=[]
    for f in sorted((OUT/'frozen').glob('*.npz')):
        ds,hs,ss=f.stem.split('_');h=int(hs);seed=int(ss);r=np.load(runs/f'{ds}_{h}.npz')
        y=r['y'];u=r['subject']
        d=np.load(f)
        info=pd.read_csv(runs/f'{ds}_{h}.csv').iloc[0]
        args=[int(info[n]) for n in 'ijab']
        for a in ['Plus','Minus']:
            fun,norm,nit=d[a+'_meta']
            aud.append(dict(ds=ds,h=h,seed=seed,arm=a,objective=fun,norm=norm,iterations=nit,upper_bound=norm**2/.002))
        for v in np.unique(u):
            m=u==v;yy=y[m];p=d['Plus'][m];q=d['Minus'][m]
            summary=lambda z:dict(**hscore(z,yy,*args),**stat(z,yy))
            rows.append(dict(ds=ds,h=h,person=v,seed=seed,**difference(summary(p),summary(q)),**paired(p,q,yy)))
    t=pd.DataFrame(rows);t.to_csv(OUT/'frozen_person.csv',index=False);pd.DataFrame(aud).to_csv(OUT/'frozen_optimization.csv',index=False)
    cols=list(t.columns[4:])
    a=t.groupby('ds',as_index=False)[cols].mean()
    a=pd.concat([a,a[a.ds.isin(main)][cols].mean().to_frame().T.assign(ds='main')])
    a.to_csv(OUT/'frozen_summary.csv',index=False)
    print(a[['ds','H','auc','F1','true_auc','changed']].round(4).to_string(index=False))
if __name__=='__main__':collect_heads();scores()
