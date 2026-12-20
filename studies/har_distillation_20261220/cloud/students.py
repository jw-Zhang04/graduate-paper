"""Deterministic acceleration-only students. Each test person's teacher targets have been rebuilt without them."""
from pathlib import Path
from scipy.special import log_softmax,softmax
from scipy.optimize import minimize
from sklearn.kernel_approximation import Nystroem
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np,sys
P=Path(__file__).parent
M=['rms','center']
def fit(x,z,hard,soft,temperature):
    W=len(x)/(12*hard.sum(0))
    w=(hard@W)[:,None]
    if soft is None: target=hard
    elif temperature==1:target=.5*(hard+soft)
    else: tsoft=softmax(np.log(np.clip(soft,1.e-9,1))/temperature,axis=1)
    def obj(flat):
        b=flat.reshape(-1,12)
        a=x@b
        l=log_softmax(a,axis=1)
        if soft is None or temperature==1:
            loss=-(w*target*l).sum()
            diff=np.exp(l)-target
        else:
            lt=log_softmax(a/temperature,axis=1)
            loss=-.5*(w*(hard*l+temperature**2*tsoft*lt)).sum()
            diff=.5*(np.exp(l)-hard+temperature*(np.exp(lt)-tsoft))
        g=x.T@(w*diff)
        g[:-1]+=b[:-1]
        return loss+.5*(b[:-1]**2).sum(),g.ravel()
    opt=minimize(obj,np.zeros(x.shape[1]*12),jac=True,method='L-BFGS-B',
                 options={'maxiter':1500,'ftol':1.e-11,'gtol':1.e-7})
    if not opt.success: raise RuntimeError(opt.message)
    return softmax(z@opt.x.reshape(-1,12),axis=1)
def routes(p,u,y):
    # shape n_records*2 x 12. Same person, class, endpoint. Average test scores over two donor cycles.
    q=p.reshape(-1,3,2,12)
    for values in (u,y):
        assert (np.ptp(values.reshape(-1,6),axis=1)==0).all()
    yield 'exact',p
    for j in (1,2):
        pp=np.roll(q,j,axis=1).reshape(p.shape)
        np.testing.assert_allclose(pp.sum(0),p.sum(0))
        yield 'donor'+str(j),pp
    yield 'person_mean',np.broadcast_to(q.mean(1,keepdims=True),q.shape).reshape(p.shape)
    yield 'class_mean',np.stack([p[y==a].mean(0) for a in range(12)])[y]
def fold(job):
    h,sm,arch=job
    tr=u!=h
    it=np.repeat(tr,2)
    xt=features[sm].reshape(-1,32).astype(float)
    sc=StandardScaler().fit(xt[it])
    x,z=sc.transform(xt[it]),sc.transform(xt[~it])
    if arch=='rbf':
        k=Nystroem(kernel='rbf',gamma=1/32,n_components=128,random_state=23)
        x=k.fit_transform(x)
        z=k.transform(z)
    x,z=[np.column_stack([j,np.ones(len(j))]) for j in [x,z]]
    yh=np.repeat(y[tr],2);uh=np.repeat(u[tr],2)
    hard=np.eye(12)[yh]
    res={}
    def add(tm,name,route,prob,base=hard,t=1):
        key='|'.join([arch,M[sm],tm,name,route])
        res[key]=fit(x,z,base,prob,t)
    add('none','hard','direct',None)
    add('none','ls','direct',None,.9*hard+.1/12)
    for tm in range(2):
        for j,n in enumerate(names):
            q=probs[h,tm,j,tr].reshape(-1,12).astype('float64')
            q/=q.sum(1,keepdims=True)
            for name,p in routes(q,uh,yh):
                add(M[tm],n,name,p)
            if T2: add(M[tm],n,'t2',q,t=2)
    return h,res
if __name__=='__main__':
    d=np.load(P/'teach.npz')
    features,u,y,names,probs=(d[k] for k in ['features','u','y','names','p'])
    T2='--t2' in sys.argv
    for i in range(14):
        assert not probs[i][:,:,u==i].any()
        np.testing.assert_allclose(probs[i][:,:,u!=i].sum(-1),1,atol=2e-6)
    allp={}
    with threadpool_limits(limits=1),ProcessPoolExecutor(max_workers=7,mp_context=mp.get_context('fork')) as pool:
        jobs=[(h,m,k) for h in range(14) for m in range(2) for k in ['linear','rbf']]
        for ii,(h,result) in enumerate(pool.map(fold,jobs)):
            for key,v in result.items():
                if key not in allp: allp[key]=np.full((990,12),np.nan)
                allp[key][np.repeat(u==h,2)]=v
            if (ii+1)%4==0:print('student fold',h+1,flush=True)
    data=np.stack(list(allp.values()))
    assert np.isfinite(data).all() and np.allclose(data.sum(-1),1)
    np.savez_compressed(P/'predictions.npz',y=np.repeat(y,2),u=np.repeat(u,2),
                        names=list(allp),p=data.astype('float32'))

