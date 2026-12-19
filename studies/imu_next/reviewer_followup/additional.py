"""Targeted follow-up to the phone g/centering reversal."""
import train as f
from train import P,M,ROOT,ProcessPoolExecutor,np,pd,ALG
import features

def start():
    f.setup()
    features.init()

def natural(job):
    m,width,k=job
    d,x,r,_,_=f.design('phone',m,width)
    out=np.full((2,2,len(d),2),-1,np.int8)
    for j in range(2):
        for a,b,c in r.transpose(0,2,1):
            if j: a,b=b,a
            tr=np.column_stack([3*a+1,3*c,3*c+1,3*c+2]).ravel()
            assert not np.intersect1d(tr//3,b).size
            ids=np.stack([a,b])
            model=f.fit('leaf1',101+k,x.reshape(-1,119)[tr],d.class_id.to_numpy()[tr//3])
            for side,idx in enumerate(ids):
                out[j,side,idx]=model.predict(x[idx][:,[0,2]].reshape(-1,119)).reshape(-1,2)
    assert out.min()>=0
    return job,out

def center(row):
    return features.compute(row)[:2]

def held(job):
    m,w,fold,k=job
    d,x,_,_,_=f.design('phone',m,w)
    t=f.t
    ix=d.fold!=fold
    it=t.fold==fold
    assert set(d.person[ix]).isdisjoint(t.person[it])
    target=f.xt[it].copy()
    if m=='center': target[...,:66]=held_acc[it]
    if w: target[...,66:118]=held_audio[it]
    model=f.fit('leaf1',2101+k,x[ix].reshape(-1,119),d.class_id.to_numpy()[ix].repeat(3))
    return job,model.predict(target.reshape(-1,119)).reshape(-1,3)

def init_held(a,b):
    global held_acc,held_audio
    f.setup()
    held_acc,held_audio=a,b

if __name__=='__main__':
    start()
    with ProcessPoolExecutor(8,initializer=start) as pool:
        for name in ALG[1:]:
            f.experiment(pool,'extra',name,['center'],1 if name in ['linear','svc'] else 40)
        ref=np.load(M/'width/predictions/inner_-1.npz')
        np.testing.assert_array_equal(ref['record'],f.d.record)
        base=ref['pred'][:2,:,1]
        alt=np.full_like(base,-1)
        for (m,w,k),p in pool.map(natural,[(m,w,k) for m in ['g','center'] for w in (0,1) for k in range(1 if m=='g' else 40)]):
            if m=='g':np.testing.assert_array_equal(p,base[w,:,k])
            else:alt[w,:,k]=p
        assert alt.min()>=0
        print('natural matched',flush=True)
        r=pd.read_csv(ROOT/'manifest.csv').query("part=='locked' and qc=='ok'").set_index('record').loc[f.t.record]
        np.testing.assert_array_equal(r.person,f.t.person)
        v=np.stack(list(pool.map(center,r[['person','timestamp','platform']].itertuples(index=False,name=None),chunksize=6)))
        np.testing.assert_allclose(v[:,0],f.xt[...,:66],atol=1e-6,rtol=1e-6)
    b=np.load(ROOT/'width/locked.npz')
    np.testing.assert_array_equal(b['record'],f.t.record)
    t=f.t
    true=np.full((2,2,40,len(t),3),-1,np.int8)
    for fold in range(5):
        z=np.load(M/f'width/predictions/outer_{fold}.npz')
        use=z['idx']<len(t)
        ids=z['idx'][use]
        np.testing.assert_array_equal(ids,np.flatnonzero(t.fold==fold))
        np.testing.assert_array_equal(z['record'][use],t.record.iloc[ids])
        true[0][:,:,ids]=z['pred'][:2,1][:,:,use]
    todo=[(m,w,i,k) for m in ['g','center'] for w in (0,1) for i in range(5) for k in range(1 if m=='g' else 40)]
    with ProcessPoolExecutor(8,initializer=init_held,initargs=(v[:,1],b['audio'][1])) as pool:
        for (m,w,i,k),p in pool.map(held,todo):
            idx=t.fold==i
            if m=='g':np.testing.assert_array_equal(p,true[0,w,k,idx])
            else:true[1,w,k,idx]=p
    assert true.min()>=0
    np.savez_compressed(P/'natural.npz',development=np.stack([base,alt]),held=true,dev=f.d.record,test=t.record)
    print('outer matched',flush=True)
