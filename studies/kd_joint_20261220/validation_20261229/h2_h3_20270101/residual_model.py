"""Held-person and within-recording diagnostics, retaining the previous physical reference."""
from thigh import D,V,OUT,FS,G,ACT,load,terms,filter_wave,verify
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.linalg import expm

ROOT=OUT/'down_residual'
ROOT.mkdir(exist_ok=True,parents=True)
DT=1/FS

def summarize(frame,keys,name):
    """Input one scalar per subject/condition/column, same draws for same roster."""
    rows=[]
    for index,group in frame.groupby(keys):
        s=group.sort_values('person').set_index('person').drop(columns=keys)
        assert s.index.is_unique and np.isfinite(s.to_numpy()).all(),index
        n=len(s)
        wt=np.random.default_rng(3001).multinomial(n,np.ones(n)/n,10000)/n
        low,high=np.quantile(wt@s.to_numpy(),[.025,.975],axis=0)
        for field,mean,lo,hi in zip(s.columns,s.mean(),low,high):
            rows.append(dict(zip(keys,index))|dict(field=field,n=n,mean=mean,lo=lo,hi=hi,
                positive=(s[field]>1e-10).sum(),negative=(s[field]<-1e-10).sum()))
    result=pd.DataFrame(rows)
    frame.to_csv(ROOT/(name+'_people.csv'),index=False)
    result.to_csv(D/(name+'.csv'),index=False,float_format='%.9g')
    return result

def by_action(t,values):
    v=t[['person','y']].assign(**values).groupby(['person','y']).mean().reset_index()
    v['action']=v.y.map(dict(enumerate(ACT)))
    stairs=v[v.y<2].drop(columns=['y','action']).groupby('person').mean().reset_index().assign(action='stairs')
    return pd.concat([v.drop(columns='y'),stairs],ignore_index=True)

def increment(w,cone=True):
    a,b=w[:,:-1],w[:,1:]
    # Right multiplication for body-frame rates, linear interpolation within a sample.
    return .5*DT*(a+b)+(DT**2/12*np.cross(a,b) if cone else 0)

def turn(v,g):
    return Rotation.from_rotvec(-v.reshape(-1,3)).apply(g.reshape(-1,3)).reshape(g.shape)

def propagate(v,g0):
    g=np.empty((len(v),100,3))
    g[:,0]=g0
    for k in range(99):
        g[:,k+1]=turn(v[:,k],g[:,k])
    return g

def angle(x,g):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(x,g),axis=-1),(x*g).sum(2)))

def phone(t,w,g):
    v=increment(w)
    dw=DT*np.diff(w,axis=1)
    def one(frac):return turn(v+frac*dw,g[:,:-1])
    e=g[:,1:]-one(0.)
    jac=(one(.001)-one(-.001))/.002
    scale=1/t.groupby(['person','y']).y.transform('size').values
    off=np.empty(len(t))
    co=[]
    for h in range(4):
        train=(t.fold!=h)&(t.y<2)
        wt=scale*train.to_numpy()
        f=(wt@(e*jac).sum((1,2)))/(wt@(jac**2).sum((1,2)))
        off[t.fold==h]=np.clip(f,-.5,.5)
        co.append(dict(fold=h,offset_samples=f,used_ms=1000*DT*np.clip(f,-.5,.5)))
    pd.DataFrame(co).to_csv(D/'residual_offsets.csv',index=False)
    errs={}
    for name,step in [('mid',increment(w,False)),('cone',v),('aligned',v+dw*off[:,None,None])]:
        errors=angle(propagate(step,g[:,0]),g)[:,1:]
        errs[name]=errors.mean(1)
        errs[name+'_end']=errors[:,-1]
    for name in ('aligned','cone'):
        errs[name+'_delta']=errs[name]-errs['mid']
    frame=by_action(t,errs)
    z=frame.query("action=='stairs'").mid.mean()
    assert abs(z-.466)<.001,z
    return summarize(frame,['action'],'residual_phone')

def slider(w,d,freq,states=False):
    # x'' + 2*zeta*n*x' + n^2*x = |w cross d|^2, s=c*x. Linear forcing interpolation.
    n=2*np.pi*freq
    mat=np.array([[0,1,0,0],[-n*n,-1.4*n,1,0],[0,0,0,1],[0,0,0,0]])
    step=expm(mat*DT)
    force=(np.cross(w,d)**2).sum(2)
    state=np.zeros((*force.shape,2))
    for k in range(99):
        state[:,k+1]=state[:,k]@step[:2,:2].T+force[:,k,None]*step[:2,2]+(
            force[:,k+1,None]-force[:,k,None])/DT*step[:2,3]
    x=state[:,:,0:1]
    dx=state[:,:,1:2]
    ddx=force[:,:,None]-1.4*n*dx-n*n*x
    if states:return x,dx,ddx
    return x*sum(terms(w,d))+2*dx*np.cross(w,d)+ddx*d

def solve(A,b,positive,cap=np.inf):
    beta=np.linalg.lstsq(A,b,rcond=None)[0]
    if positive and (beta[-1]<0 or beta[-1]>cap):
        beta[-1]=np.clip(beta[-1],0,cap)
        beta[:-1]=np.linalg.lstsq(A[:-1,:-1],b[:-1]-A[:-1,-1]*beta[-1],rcond=None)[0]
    return beta

def masks(t,mode):
    if mode=='held':
        weights=1/t.groupby(['person','y']).y.transform('size').values
        for h in range(4):
            fit=np.flatnonzero((t.fold!=h)&(t.y<2))
            test=np.flatnonzero(t.fold==h)
            assert set(t.person.values[fit]).isdisjoint(t.person.values[test])
            yield h,fit,test,weights[fit]
    else:
        for rec,ix in t.groupby(['person','trial']).indices.items():
            assert np.all(np.diff(t.start.values[ix])==100)
            cut=len(ix)//2
            a,b=ix[:cut],ix[cut:]
            fit,test=(a,b) if mode=='later' else (b,a)
            yield str(rec),fit,test,np.ones(len(fit))

def models(t,g,w,y):
    d=g.mean(1,keepdims=True)
    d=d/np.linalg.norm(d,axis=2,keepdims=True)
    base=filter_wave(np.stack([sum(terms(w,e)) for e in np.eye(3)],axis=-1),6)
    extra={f:filter_wave(slider(w,d,f),6) for f in (4,3,6)}
    variants={'rigid':None,'slide4':extra[4],'slide3':extra[3],'slide6':extra[6],
              'cap4':extra[4],'free4':extra[4],'shift4':np.roll(extra[4],25,axis=1)}
    target=filter_wave(y,6)
    Y=target.reshape(len(t),-1)
    rows=[]
    coeff=[]
    for mode in ('held','later','earlier'):
        pred={}
        for name,x in variants.items():
            if mode=='earlier' and name not in ('rigid','slide4'):continue
            X=base if x is None else np.concatenate((base,x[...,None]),axis=3)
            X=X.reshape(len(t),-1,X.shape[-1])
            A=X.transpose(0,2,1)@X
            b=(X.transpose(0,2,1)@Y[...,None])[...,0]
            out=np.full_like(Y,np.nan)
            for key,tr,te,wt in masks(t,mode):
                beta=solve(np.einsum('i,ijk->jk',wt,A[tr]),wt@b[tr],name not in ('rigid','free4'),.20 if name=='cap4' else np.inf)
                out[te]=X[te]@beta
                coeff.append(dict(mode=mode,model=name,key=key,r=np.linalg.norm(beta[:3]),
                                  coupling=beta[3] if len(beta)>3 else np.nan))
            ok=np.isfinite(out).all(1)
            pred[name]=out[ok].reshape(-1,80,3)
        sub=t[ok].reset_index(drop=True)
        yy=target[ok]
        assert np.isfinite(yy).all()
        if mode=='later':
            # Match the previous calibration by physical row keys.
            old=pd.read_csv(OUT/'thigh_later.csv')
            keys=['person','y','trial','start']
            for_compare=sub[keys].assign(skill=1-((yy-pred['rigid'])**2).sum((1,2))/(yy**2).sum((1,2)))
            matched=old.merge(for_compare,on=keys,validate='1:1')
            assert len(matched)==len(old)==1196
            np.testing.assert_allclose(matched.fit,matched.skill,atol=1e-8)
        energy={'ref':(yy**2).sum((1,2))}
        for name,pr in pred.items():energy[name]=((yy-pr)**2).sum((1,2))
        per=sub[['person','y']].assign(**energy).groupby(['person','y']).mean()
        skills=100*(1-per[list(pred)].div(per.ref,axis=0))
        for name in pred:
            if name!='rigid':skills[name+'_delta']=skills[name]-skills.rigid
        by=skills.reset_index()
        rows.append(by_action(by,{key:by[key] for key in skills}).assign(mode=mode))
        if mode!='held':
            np.savez_compressed(ROOT/(mode+'.npz'),ids=np.flatnonzero(ok),
                       target=yy,rigid=pred['rigid'],slide4=pred['slide4'])
    pd.DataFrame(coeff).to_csv(ROOT/'coefficients.csv',index=False)
    data=pd.concat(rows,ignore_index=True)
    full=data[data['mode']!='earlier']
    other=data[data['mode']=='earlier'].dropna(axis=1)
    return (summarize(full,['mode','action'],'residual_coupling'),
            summarize(other,['mode','action'],'residual_reverse'))

def run():
    verify()
    # Exact unit step response for a constant rotation orthogonal to d.
    z=.7
    n=8*np.pi
    ts=np.arange(100)/FS
    nu=n*np.sqrt(1-z**2)
    sol=(1-np.exp(-z*n*ts)*(np.cos(nu*ts)+z*n/nu*np.sin(nu*ts)))/n**2
    xyz=np.zeros((1,100,3));xyz[:,:,0]=1
    val,_,_=slider(xyz,np.array([0.,1.,0.]),4,states=True)
    np.testing.assert_allclose(val.ravel(),sol,atol=1e-14)
    t,g,w,y=load()
    # Verify the sign of the coning term against finely subdivided body-rate integration.
    a=np.array([2.,0,0]);b=np.array([0,3.,0])
    exact=Rotation.identity()
    for s in (np.arange(200)+.5)/200:
        exact=exact*Rotation.from_rotvec((a*(1-s)+b*s)*DT/200)
    test=np.array([[a,b]])
    assert np.linalg.norm(increment(test)[0,0]-exact.as_rotvec())<1e-5
    print(phone(t,w,g).query("field in ('mid','cone_delta','aligned_delta')").round(6).to_string(index=False))
    r,_=models(t,g,w,y)
    assert abs(r.query("mode=='held' and action=='stairs' and field=='rigid'")['mean'].item()-6.681278)<.001
    print(r.query("field in ('rigid','slide4_delta','shift4_delta','free4_delta') and action in ('stairs','down')").round(4).to_string(index=False))
if __name__=='__main__':run()
