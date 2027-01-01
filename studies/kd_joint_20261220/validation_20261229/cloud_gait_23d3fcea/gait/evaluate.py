"""Readout, surrogate and architecture controls. No weight updates."""
from common import *
from phase import REPS
ARMS=['P3','P6','M3','M6','CE','LS10','S3a','S6a']
def hidden(net,x):
    def fun(v):
        z=net.conv(channels(v))
        return torch.cat((z.mean(2),z.amax(2)),1)
    return torch.cat([fun(u) for u in x.split(192)])
def dense(net,x):
    # Exactly the same BN and kernels at ALL valid centers. Discard two endpoints
    # so the first-difference padding cannot enter. Reverse all five channels.
    def compute(a):
        for i,d in enumerate((1,2,4)):
            a=F.conv1d(a,net.conv[3*i].weight,dilation=d)
            a=net.conv[3*i+2](net.conv[3*i+1](a))
        assert a.shape[2]==70
        a=a[:,:,1:-1]
        return net.head(torch.cat([a.mean(2),a.amax(2)],dim=1))
    v=channels(x)
    return np.stack([torch.cat([compute(a) for a in y.split(128)]).numpy() for y in (v,v.flip(-1))])
def ref(net,t,train,k,j):
    z=hidden(net,train).numpy().astype(float)
    y=t.y.values;cells=t.groupby(['person','y']).ngroup().values
    w=1/np.bincount(cells)[cells];means=np.stack([np.average(z[y==i],axis=0,weights=w[y==i]) for i in range(k)])
    U=net.head.weight.detach().numpy().astype(float)
    V=np.linalg.svd(U[1:]-U[0],full_matrices=True)[2]
    assert np.linalg.matrix_rank(U[1:]-U[0])==k-1
    null=V[k-1:].T
    assert np.max(abs((U[1:]-U[0])@null))<1e-6
    def metric(basis):
        d=(z[y==j]-means[j])@basis
        v=w[y==j];v=v/v.sum()
        cov=d.T@(d*v[:,None])
        inv=np.linalg.inv(.9*cov+.1*np.trace(cov)/len(cov)*np.eye(len(cov)))
        def dist(a):
            r=(a-means[j])@basis
            return np.maximum(((r@inv)*r).sum(1),0)**.5
        # approximate 95th percentile weighted by people in the training split
        rr=dist(z[y==j]);s=rr.argsort()
        cutoff=rr[s[np.searchsorted(v[s].cumsum(),.95)]]
        return lambda a:dist(a)/cutoff
    full=metric(np.eye(z.shape[1]));orth=metric(null)
    def getstats(z):
        a=z.numpy().astype(float)
        sim=(a@means.T)/np.maximum(np.linalg.norm(a,axis=1)[:,None]*np.linalg.norm(means,axis=1)[None,:],1e-12)
        return np.c_[full(a),orth(a),sim[:,j],sim.argmax(1)==j]
    return getstats
@torch.inference_mode()
def run(key):
    ds,h=key;k,t,u,a,ev,design=inputs(ds,h);dest=LABELS[ds].split().index('stairs' if ds=='WISDM' else 'down')
    records=[]
    for seed in SEEDS:
        for arm in ARMS:
            f=stem(ds,h,seed,arm);net=model(k,f)
            def both(x):return np.stack([forward(net,x),forward(net,x.flip(-1))])
            z=both(ev);native=np.load(f.with_suffix('.npz'))['logits']
            err=np.max(abs(z[0]-native));assert err<2e-5
            records.append([ds,h,seed,arm,len(ev),err,int((z[0].argmax(-1)!=native.argmax(-1)).sum())])
            r={'z':z}
            if arm=='P3':
                refs=ref(net,t,a,k,dest)
                def embed(x):
                    vec=hidden(net,x)
                    return net.head(vec).numpy(),refs(vec)
                a0,d0=embed(ev);a1,d1=embed(ev.flip(-1))
                np.testing.assert_allclose(z,np.stack([a0,a1]),atol=1e-5)
                r.update(dense=dense(net,ev),geometry=np.stack([d0,d1]))
                b=channels(ev)
                f5=net.head
                def cut(xx):
                    z0=net.conv(xx);return f5(torch.cat([z0.mean(2),z0.amax(2)],1))
                r['rev5']=torch.cat([cut(q) for q in b.flip(-1).split(192)]).numpy()
                ft=[];it=[];shapes=[]
                for rep in range(REPS):
                    with np.load(C/f'phase_{ds}_{h}_{rep}.npz') as tmp:
                        x=torch.from_numpy(tmp['ft']);ft.append(both(x))
                        if rep<2:
                            t0,dft=embed(x);shapes.append(dft)
                            x=torch.from_numpy(tmp['it']);it.append(both(x));t1,dit=embed(x);shapes.append(dit)
                r.update(ft=np.stack(ft),it=np.stack(it),sur_geo=np.stack(shapes))
            np.savez_compressed(D/'predictions'/f'{ds}_{h}_{seed}_{arm}.npz',**r)
    print(ds,h,flush=True)
    return records
if __name__=='__main__':
    (D/'predictions').mkdir(exist_ok=True)
    rows=parallel(run,[(d,h) for d in DS for h in FOLDS])
    pd.DataFrame(sum(rows,[]),columns=['ds','h','seed','arm','windows','max_abs_error','replay_flips']).to_csv(D/'inference_checks.csv',index=False)
