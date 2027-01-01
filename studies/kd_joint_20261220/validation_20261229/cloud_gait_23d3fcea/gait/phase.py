"""Preserve the full multichannel cross-periodogram or the axis-wise marginals. No zero-error claim for both."""
from common import *
from scipy.fft import rfft,irfft
REPS=8
ITERS=32
def scrambled(a,rng):
    f=rfft(a,axis=-1)
    u=np.exp(2j*np.pi*rng.random((len(f),1,f.shape[-1])))
    u[:,:,[0,-1]]=1
    g=f*u
    x=irfft(g,n=a.shape[-1],axis=-1)
    z=rfft(x,axis=-1)
    for j in range(3):
        np.testing.assert_allclose(z*np.conj(z[:,j:j+1]),f*np.conj(f[:,j:j+1]),rtol=1e-9,atol=1e-9)
    return x
def remap(x,sorted_a):
    rank_idx=np.argsort(x,axis=2,kind="stable")
    ans=np.empty_like(x)
    np.put_along_axis(ans,rank_idx,sorted_a,axis=2)
    return ans
def iterative(a,b):
    # Exact orthogonal projection at each frequency onto {F[k]*exp(i theta)}.
    f=rfft(a,axis=-1);s=np.sort(a,axis=2)
    u=remap(b,s)
    for _ in range(ITERS):
        v=rfft(u,axis=-1)
        inner=(v*f.conj()).sum(1,keepdims=True)
        c=inner/np.maximum(abs(inner),1e-60)
        c[abs(inner)<1e-60]=1
        c[:,:,0]=1
        u=remap(irfft(f*c,n=100,axis=2),s)
    assert np.array_equal(np.sort(u,axis=-1),s)
    return u
def errors(a,b):
    f=rfft(a,axis=2)[:,:,1:];g=rfft(b,axis=2)[:,:,1:]
    # One-sided, non-DC relative errors in axis amplitudes and cross-periodogram Frobenius norm
    def rel(x,y):return (np.sum(abs(x-y)**2,axis=(1,2))/np.maximum(np.sum(abs(x)**2,axis=(1,2)),1e-24))**.5
    amp=rel(abs(f),abs(g))
    ss=(abs(f)**2).sum(1);tt=(abs(g)**2).sum(1)
    err=(np.maximum((ss**2+tt**2-2*abs((f.conj()*g).sum(1))**2).sum(1),0)/np.maximum((ss**2).sum(1),1e-26))**.5
    marg=rel(np.sort(a-a.mean(2,keepdims=True),axis=2),np.sort(b-a.mean(2,keepdims=True),axis=2))
    return np.array([amp,err,marg]).T
def run(key):
    ds,h=key
    _,_,u,_,ev,_=inputs(ds,h)
    rng=np.random.default_rng([79120,list(FILES).index(ds),h])
    a=ev.numpy().astype(float);records=[]
    for rep in range(REPS):
        b=scrambled(a,rng)
        save={'ft':b.astype('f')}
        if rep<2:
            v=np.concatenate([iterative(c,t) for c,t in zip(np.array_split(a,10),np.array_split(b,10))])
            save['it']=v.astype('f')
            errors1=errors(a,b);errors2=errors(a,v)
            for tag,e in [('ft',errors1),('it',errors2)]:
                rec=u.copy();rec['ds']=ds;rec['rep']=rep;rec['method']=tag
                rec[['amplitude_error','matrix_error','marginal_error']]=e;records.append(rec)
        np.savez(C/f'phase_{ds}_{h}_{rep}.npz',**save)
    print('phase',ds,h,flush=True)
    return pd.concat(records)
if __name__=='__main__':
    z=pd.concat(parallel(run,[(d,h) for d in DS for h in FOLDS],3))
    z.to_csv(D/'surrogate_diagnostics.csv.gz',index=False,float_format='%.9g')
    z.groupby(['ds','method'])[['amplitude_error','matrix_error','marginal_error']].quantile([.5,.9,.95]).to_csv(D/'surrogate_quantiles.csv')
