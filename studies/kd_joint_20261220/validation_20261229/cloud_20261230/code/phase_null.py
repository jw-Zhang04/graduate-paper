"""Post-hoc exact zero-mean random phase null. 1/L of offsets are truly in phase by design."""
from time_task import *
(OUT/'null').mkdir(exist_ok=True)
def run_phase(job):
    ds,h,seed=job
    t,e,ix,wt,a,z=stream(ds,h,seed)
    x=normalized(a[:,:3])
    q=torch.from_numpy(target(centers(ds,h,seed)['6'],t.y.values[ix]))
    w=torch.tensor(wt,dtype=torch.float32)
    ts,mask=targets_time(ds,h,seed,t,ix,a)
    del a
    g=ts['Sync']
    n,L=g.shape
    rng=np.random.default_rng([seed,h,404])
    o=rng.integers(0,L,size=(n,1))
    v=g[torch.arange(n)[:,None],torch.from_numpy((np.arange(L)-o)%L)]
    meta=dict(ds=ds,h=h,seed=seed,L=L,rate=np.average(o[:,0]==0,weights=wt*mask.numpy()),
       empirical_cos=np.average(F.cosine_similarity(v,g).numpy(),weights=wt*mask.numpy()))
    pd.DataFrame([meta]).to_csv(OUT/'null'/f'{ds}_{h}_{seed}.csv',index=False)
    for arch in ('base','wide'):
        train_aux(ds,h,seed,arch,'Phase',x,z,e,w,q,{'Phase':v},mask)
if __name__=='__main__':
    parallel(run_phase,[(d,h,s) for s,h,d in product(SEEDS,range(4),SETS)],int(sys.argv[1]))

