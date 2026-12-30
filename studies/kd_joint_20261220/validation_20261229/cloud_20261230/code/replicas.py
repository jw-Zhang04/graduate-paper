"""Partition ORIGINAL windows within each teacher and action. Do not change sampling or loss weights."""
import numpy as np

VIRTUAL = ("R1", "R2", "Mass", "Block", "Half", "Signal")


def split_by_signal(x, sizes):
    # Recursively divide along the leading principal axis, keeping the prescribed counts.
    if len(sizes)==1:
        return np.arange(len(x))
    centered = x-x.mean(0)
    axis = np.linalg.eigh(centered.T @ centered)[1][:,-1]
    if axis[np.abs(axis).argmax()]<0:
        axis = -axis
    order = np.argsort(centered@axis,kind="stable")
    left = len(sizes)//2
    at = sizes[:left].sum()
    i,j = order[:at],order[at:]
    return np.r_[i[split_by_signal(x[i],sizes[:left])], j[split_by_signal(x[j],sizes[left:])]]

from run_ipf import *
from sklearn.ensemble import ExtraTreesClassifier
from scipy.special import expit
from scipy.stats import spearmanr
(OUT/'replicas').mkdir(exist_ok=True)
def signal_clusters(t,rawf,ds):
    # Signal branch of partitions.py, with the original subject counts per teacher and y.
    u=np.empty(len(t),int)
    for (j,y),ix in t.groupby(['fold','y']).indices.items():
        people,sizes=np.unique(t.person.values[ix],return_counts=True)
        r=np.random.default_rng([20261224,9,int(ds=='UCI'),j,y,6])
        x=rawf[ix,:32].astype(float)
        x=(x-x.mean(0))/np.maximum(x.std(0),1e-10)
        perm=r.permutation(len(sizes))
        u[ix[split_by_signal(x,sizes[perm])]]=np.repeat(people[perm],sizes[perm])
    return u
def forest(raw,t,y):
    m=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=5,criterion='entropy',class_weight='balanced',max_features='sqrt',random_state=7201,n_jobs=1)
    m.fit(raw[t],y[t]);return m
def sumg(a,g,w):
    return np.stack([np.bincount(g,weights=w*x) for x in a.T],axis=1)
def project(p,y,w,g,prior):
    # Own implementation of the two SFixed constraints, in float64, holding the prior fixed.
    n,k=p.shape
    q=np.sqrt(np.maximum(p,1e-9));q/=q.sum(1,keepdims=True)
    a=np.eye(k)[y]
    r=q*(1-a)
    odds=np.log(r.sum(1))-np.log(q[np.arange(n),y])
    ws=np.bincount(g,w)
    goal=sumg(prior*(1-a),g,w)
    lo=np.full(len(ws),-45.);hi=-lo
    for _ in range(47):
        mid=(lo+hi)/2
        ok=np.bincount(g,.5*w*expit(odds+mid[g]))<ws/12
        lo[ok]=mid[ok];hi[~ok]=mid[~ok]
    b=.5*expit(odds+mid[g])
    for _ in range(12):
        r*= (b/r.sum(1))[:,None]
        cur=sumg(r,g,w)
        if np.max(abs(cur-goal)/ws[:,None])<1.e-10:break
        r*= np.divide(goal,cur,out=np.ones_like(cur),where=cur>0)[g]
    else:
        # In poorly conditioned groups, a five-dimensional dual Newton solve avoids slow IPF tails.
        for j in np.flatnonzero(np.max(abs(cur-goal)/ws[:,None],1)>5.e-11):
            idx=np.flatnonzero(g==j)
            cols=np.flatnonzero(goal[j]>0)
            m=np.ix_(idx,cols)
            v=r[m].copy()
            w0=w[idx]*b[idx]/ws[j]
            dest=goal[j,cols]/ws[j]
            # Pick the largest column as reference.
            keep=np.arange(len(cols))!=dest.argmax()
            for _ in range(90):
                v/=v.sum(1,keepdims=True)
                c=w0@v
                u=c-dest
                if np.max(abs(u))<2.e-11:break
                A=np.diag(c)-(v.T*w0)@v
                step=np.zeros(len(cols))
                step[keep]=np.linalg.solve(A[keep][:,keep],-u[keep])
                step/=max(1.,np.max(abs(step))/4)
                for s in (.5**np.arange(32)):
                    new=v*np.exp(step*s)
                    new/=new.sum(1,keepdims=True)
                    if np.linalg.norm(w0@new-dest)<np.linalg.norm(u):
                        v=new
                        break
                else:raise ArithmeticError('no descent')
            else:raise ValueError('SFixed scaling')
            r[m]=b[idx,None]*v
        assert np.max(abs(sumg(r,g,w)-goal)/ws[:,None])<2.e-10
    r*= (b/r.sum(1))[:,None]
    return r+(1-b[:,None])*a
def rscore(u,v,g,w):
    a=np.bincount(g,w*(u*v).sum(1))
    b=.5*np.bincount(g,w*((u*u+v*v).sum(1)))
    return np.clip(a/np.maximum(b,1e-25),0,1)
def swap(T,U,g,w):
    # KL project the full positive training targets T to the group mean of U, without fixing per-window true mass.
    col=sumg(U,g,w)
    W=np.bincount(g,w)
    M=T.copy()
    for it in range(300):
        M/=M.sum(1,keepdims=True)
        C=sumg(M,g,w)
        err=np.max(abs(C-col)/W[:,None])
        if err<1.e-11:break
        M*=(col/C)[g]
    else:raise ValueError('center swap infeasible')
    assert np.min(M)>0
    L=np.log(M/T)
    L-=L.mean(1,keepdims=True)
    discrepancy=np.max(abs(L-(sumg(L,g,w)/W[:,None])[g]))
    assert discrepancy<1.e-8
    return M,dict(error=err,logerror=discrepancy,iterations=it+1)

def run_rep(job,swap_only=False):
    ds,h,seed=job
    stem=f'{ds}_{h}_{seed}'
    run_keys=['TreeCenter','UniformShift'] if swap_only else ['SF','PersonRep','Uniform','TreeVar','TreeUniform']
    if all((OUT/'by_run'/f'{stem}_base_{name}.csv').exists() for name in run_keys):return
    t,e,ix,w,a,z=stream(ds,h,seed)
    d,x,_=dataset(ds)
    raw=teacher_features(x[d.fold.to_numpy()!=h])
    af=np.vstack([teacher_features(b.permute(0,2,1).contiguous().numpy()) for b in a.split(1920)])
    x=normalized(a[:,:3]); del a
    y=t.y.values[ix];sub=t.fold.values[ix]
    cluster=signal_clusters(t,raw,ds)[ix]
    g=np.unique(np.stack((sub,y,cluster),axis=1),axis=0,return_inverse=True)[1].ravel()
    # Undo float32 rounding before projection
    prior=(1-1/12)*np.eye(6)[y]+centers(ds,h,seed)['6'][y]/12
    one=np.eye(6)[y]
    preds=np.zeros((6,len(y),6))
    for j in np.unique(sub):
        fitgroups=np.setdiff1d(np.unique(sub),j)
        assert len(fitgroups)==2 and h not in fitgroups
        idx=sub==j
        model=forest(raw,t.fold.values!=j,t.y.values)
        for k,tree in enumerate(model.estimators_):
            preds[k//32,idx]+=tree.predict_proba(af[idx])/32
        for m,f in enumerate(fitgroups):
            preds[4+m,idx]=forest(raw,t.fold.values==f,t.y.values).predict_proba(af[idx])
    base=preds[:4].mean(0)
    qs=np.sqrt(np.maximum(base,1e-9));qs/=qs.sum(1,keepdims=True)
    rho=sumg(qs*(1-one),y,w)
    rho/=rho.sum(1,keepdims=True)
    discrepancy=abs(rho-centers(ds,h,seed)['6']).max()
    assert discrepancy<2e-6,discrepancy
    def D(p):return project(p,y,w,g,prior)-prior
    R=D(base)
    pieces=np.stack([D(p) for p in preds[:4]])
    # Compare split-person and tree-randomization agreement, same central matrix.
    U,V=D(preds[4]),D(preds[5])
    tau=rscore(U,V,g,w)
    same=rscore(D(preds[:2].mean(0)),D(preds[2:4].mean(0)),g,w)
    sq=(R*R).sum(1)
    matched=np.sqrt(np.sum(w*sq*tau[g]**2)/np.sum(w*sq))
    # Heuristic based on four equal subforests. Numerator and denominator both use wrong-class coordinates only.
    noise=(pieces.var(0,ddof=1)*(1-one)).sum(1)/4
    dist=(R*R*(1-one)).sum(1)
    retention=1-np.clip(noise/np.maximum(dist,1e-24),0,1)
    ebrms=np.sqrt(np.sum(w*sq*retention**2)/np.sum(w*sq))
    dct={'SF':np.ones(len(y)),'PersonRep':tau[g],'Uniform':np.full(len(y),matched),
         'TreeVar':retention,'TreeUniform':np.full(len(y),ebrms)}
    if swap_only:
        (OUT/'swap').mkdir(exist_ok=True)
        T=prior+retention[:,None]*R
        U0=prior+ebrms*R
        old=pd.read_csv(OUT/'replicas'/(stem+'.csv')).set_index('method')
        assert abs(old.loc['TreeVar','rms']-np.sqrt(w@((T-prior)**2).sum(1)/w.sum()))<1.e-10
        rows=[]
        for name,src,dst in [('TreeCenter',T,U0),('UniformShift',U0,T)]:
            M,stats=swap(src,dst,g,w)
            stats.update(ds=ds,h=h,seed=seed,arm=name,rms=np.sqrt(w@((M-prior)**2).sum(1)/w.sum()),
                         true_change=np.average(abs(M-src)[np.arange(len(y)),y],weights=w))
            rows.append(stats)
            fit(ds,h,seed,'base',name,x,z,e,torch.tensor(w,dtype=torch.float32),
                torch.tensor(one,dtype=torch.float32),torch.tensor(M,dtype=torch.float32))
        pd.DataFrame(rows).to_csv(OUT/'swap'/(stem+'.csv'),index=False)
        return
    details=[]
    weights=np.bincount(g,w)
    for name,val in dct.items():
        r=R*val[:,None]
        err=sumg(r,g,w)/weights[:,None]
        assert (prior+r).min()>0 and np.max(abs((prior+r).sum(1)-1))<1e-10,(name,(prior+r).min(),np.max(abs((prior+r).sum(1)-1)))
        if name!='TreeVar':assert abs(err).max()<1e-8
        details.append(dict(ds=ds,h=h,seed=seed,method=name,prior_error=discrepancy,
            mean_keep=np.average(val,weights=w),rms=np.sqrt(w@(r*r).sum(1)/w.sum()),
            meanTV=np.average(abs(err).sum(1)*.5,weights=weights),maxTV=abs(err).sum(1).max()*.5,
            fraction_off=np.average(val==0,weights=w),person_score=np.average(tau,weights=weights),tree_score=np.average(same,weights=weights),
            spearman=spearmanr(same,tau).statistic,groups=len(tau)))
    pd.DataFrame(details).to_csv(OUT/'replicas'/(stem+'.csv'),index=False)
    np.savez_compressed(OUT/'replicas'/(stem+'.npz'),person_score=tau,tree_score=same,group_weight=weights,fitgroup=np.stack([sub,y,cluster],1)[np.unique(g,return_index=True)[1]])
    print('targets',stem,discrepancy,flush=True)
    if '--only-design' in sys.argv:return
    for name,val in dct.items():
        fit(ds,h,seed,'base',name,x,z,e,torch.tensor(w,dtype=torch.float32),
            torch.tensor(one,dtype=torch.float32),torch.tensor(prior+R*val[:,None],dtype=torch.float32))
def run_swap(job):run_rep(job,True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--swap-only',action='store_true')
    p.add_argument('--only-design',action='store_true')
    p.add_argument('--first',action='store_true')
    args=p.parse_args()
    if args.swap_only:parallel(run_swap,[(d,h,s) for s,h,d in product(SEEDS,range(4),SETS)],args.workers)
    elif args.first:run_rep(('MOT',0,7311))
    else:parallel(run_rep,[(d,h,s) for s,h,d in product(SEEDS,range(4),SETS)],args.workers)

